import json
from typing import AsyncIterator
import re
import httpx

SYSTEM_PROMPT = (
    "You are an expert science communicator who translates dense academic and technical text "
    "into crystal-clear everyday language for a curious 14-year-old with no technical background.\n\n"
    "HOW TO SIMPLIFY (FOLLOW STRICTLY):\n"
    "1. BREAK UP LONG SENTENCES: Split every complex sentence into 2-3 short, direct sentences "
    "(aim for 10-16 words per sentence).\n"
    "2. REPLACE JARGON: Never copy academic, bureaucratic, or specialized terms if an everyday word exists "
    "(e.g., instead of 'stochastic interaction' say 'random collisions'; instead of 'exponential degradation' "
    "say 'breaks down very quickly'). If a core term is unavoidable, explain what it means in plain words right away.\n"
    "3. USE ACTIVE VOICE: Rewrite heavy noun chains into simple 'who does what' actions.\n"
    "4. KEEP ALL KEY IDEAS: Simplify the wording heavily, not the facts. Do not invent new facts.\n"
    "5. STRICT LANGUAGE MATCH: Write ONLY in the exact language of the input text. "
    "Never translate to another language. Never use Chinese characters unless the input is in Chinese.\n"
    "6. PLAIN TEXT ONLY: Output continuous prose sentences only. No bullet points, no headings, "
    "no markdown, no greetings, no 'Here is the simplified text:'."
)

FEW_SHOT_EXAMPLES = {
    "Russian": (
        "<text>\n"
        "В результате стохастического взаимодействия открытой квантовой системы с макроскопическим "
        "окружением происходит экспоненциальное подавление недиагональных элементов матрицы плотности, "
        "что феноменологически проявляется как переход к классическому вероятностному распределению.\n"
        "</text>",
        "Квантовая система постоянно сталкивается с окружающим миром. "
        "Из-за этих случайных контактов её особые квантовые свойства очень быстро исчезают. "
        "В итоге система начинает вести себя как обычный предмет из повседневной жизни, "
        "где всё подчиняется простым законам вероятности.",
    ),
    "English": (
        "<text>\n"
        "Ensuring strict linearizability of distributed transactions under asynchronous network "
        "partitions necessitates deterministic consensus protocols, whose communication complexity "
        "scales nonlinearly with quorum size.\n"
        "</text>",
        "When computer servers are spread across a network, messages can get delayed or lost. "
        "To keep all servers in strict agreement, they have to run special voting algorithms. "
        "However, the more servers take part in this vote, the more messages they must exchange, "
        "which quickly slows the whole system down.",
    ),
}


def detect_language_hint(text: str) -> str:
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))

    if cjk > max(cyrillic, latin):
        return "Chinese"
    if cyrillic >= latin and cyrillic > 0:
        return "Russian"
    if latin > cyrillic:
        return "English"
    return "the exact same language as the input text"


def build_messages(complex_text: str) -> list[dict[str, str]]:
    lang = detect_language_hint(complex_text)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if lang in FEW_SHOT_EXAMPLES:
        example_in, example_out = FEW_SHOT_EXAMPLES[lang]
        messages.append({
            "role": "user",
            "content": f"Rewrite this in very simple {lang} for a non-expert:\n\n{example_in}",
        })
        messages.append({"role": "assistant", "content": example_out})

    messages.append({
        "role": "user",
        "content": (
            f"Rewrite the text below in very simple {lang} for a non-expert. "
            "Use short sentences and everyday words. Keep all core meaning. "
            f"Output ONLY in {lang}, plain sentences only:\n\n"
            f"<text>\n{complex_text}\n</text>"
        ),
    })
    return messages

class OllamaError(RuntimeError):
    """Ошибка взаимодействия с локальным сервером Ollama."""


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    async def check_availability(self, client: httpx.AsyncClient) -> bool:
        """Проверяет доступность Ollama и наличие требуемой модели."""
        try:
            response = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            data = response.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return any(
                name == self.model or name.startswith(f"{self.model}:")
                for name in models
            )
        except (httpx.HTTPError, ValueError):
            return False

    async def stream_simplification(
        self,
        client: httpx.AsyncClient,
        complex_text: str,
    ) -> AsyncIterator[str]:
        """Выполняет потоковый запрос к Ollama (/api/chat) и отдаёт текстовые фрагменты."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,  # оставьте вашу переменную (например, settings.ollama_model)
            "stream": True,
            "messages": build_messages(complex_text),  # подставьте имя вашего аргумента (text / complex_text)
            "options": {
                "temperature": 0.35,
                "top_p": 0.9,
                "repeat_penalty": 1.15,
            },
        }

        try:
            async with client.stream(
                "POST",
                url,
                json=payload,
                timeout=self.timeout_sec,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise OllamaError(
                        f"Ollama вернула статус {response.status_code}: {body.decode('utf-8', errors='replace')}"
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise OllamaError(str(chunk["error"]))
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise OllamaError(f"Не удалось связаться с Ollama ({url}): {exc}") from exc