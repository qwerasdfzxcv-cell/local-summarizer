"""STT 전사본을 LLM으로 요약한다. provider: ollama / claude / gemini / openrouter / openai(호환 서버).

환경변수 (인자로도 지정 가능):
  LLM_PROVIDER   ollama(기본) | claude | gemini | openrouter | openai
  LLM_MODEL      생략 시 provider별 기본값
  LLM_BASE_URL   생략 시 provider별 기본값 (사내 서버 주소 등으로 덮어쓸 때)
  LLM_API_KEY    생략 시 provider별 키 변수 사용:
                 ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY (openai는 선택)
  LLM_TIMEOUT    초, 기본 300
  OLLAMA_NUM_CTX ollama 컨텍스트 길이, 기본 8192

openai = llama.cpp server / vLLM / LM Studio 등 OpenAI 호환 /v1/chat/completions 서버.
의존성 없음 (표준 라이브러리만 사용).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "너는 회의/강의 전사본을 요약하는 어시스턴트다. "
    "전사본은 음성인식 결과라 오탈자와 말 끊김이 있을 수 있다. "
    "원문에 없는 내용은 지어내지 말고, 한국어로 간결하게 작성한다."
)

FINAL_PROMPT = """다음 전사본을 아래 형식의 마크다운으로 요약해줘.

## 한 줄 요약
## 주요 논의 내용
(불릿)
## 결정 사항
(없으면 '없음')
## 액션 아이템
(담당자/기한이 언급되면 포함, 없으면 '없음')

전사본:
{text}"""

CHUNK_PROMPT = """다음은 긴 전사본의 일부분이다. 핵심 내용, 결정 사항, 할 일을 빠짐없이 불릿으로 요약해줘.

전사본(일부):
{text}"""

MERGE_PROMPT = """다음은 한 전사본을 여러 구간으로 나눠 각각 요약한 결과다. 이를 하나로 합쳐 아래 형식의 마크다운으로 정리해줘. 중복은 제거한다.

## 한 줄 요약
## 주요 논의 내용
(불릿)
## 결정 사항
(없으면 '없음')
## 액션 아이템
(담당자/기한이 언급되면 포함, 없으면 '없음')

구간별 요약:
{text}"""


class LLMError(RuntimeError):
    pass


PROVIDERS = {
    #            기본 base_url                                  기본 모델                  키 환경변수
    "ollama":     ("http://localhost:11434",                    "qwen2.5:7b-instruct",     None),
    "openai":     ("http://localhost:8080/v1",                  "default",                 None),
    "openrouter": ("https://openrouter.ai/api/v1",              "anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
    "claude":     ("https://api.anthropic.com",                 "claude-sonnet-5-5",       "ANTHROPIC_API_KEY"),
    "gemini":     ("https://generativelanguage.googleapis.com", "gemini-2.5-flash",        "GEMINI_API_KEY"),
}


class LLMClient:
    def __init__(self, provider=None, model=None, base_url=None, api_key=None, timeout=None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
        if self.provider not in PROVIDERS:
            raise LLMError(f"지원하지 않는 provider: {self.provider} (가능: {', '.join(PROVIDERS)})")
        d_url, d_model, key_env = PROVIDERS[self.provider]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or d_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or d_model
        self.api_key = api_key or os.getenv("LLM_API_KEY") or (os.getenv(key_env) if key_env else None)
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT", "300"))
        if key_env and not self.api_key:
            raise LLMError(f"{self.provider}: API 키가 없습니다 ({key_env} 또는 LLM_API_KEY 설정)")

    def _post(self, url, body, headers):
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            raise LLMError(f"{self.provider} 서버 오류 {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"{self.provider} 연결 실패 ({url}): {e}") from e

    def chat(self, user: str, system: str = SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        p = self.provider
        try:
            if p == "ollama":
                # 네이티브 API: OpenAI 호환 경로는 num_ctx를 못 줘서 기본 4096에서 조용히 잘림
                base = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
                d = self._post(f"{base}/api/chat", {
                    "model": self.model, "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "options": {"temperature": temperature, "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192"))},
                }, {})
                return d["message"]["content"].strip()

            if p in ("openai", "openrouter"):
                h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                d = self._post(f"{self.base_url}/chat/completions", {
                    "model": self.model, "temperature": temperature, "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                }, h)
                return d["choices"][0]["message"]["content"].strip()

            if p == "claude":
                d = self._post(f"{self.base_url}/v1/messages", {
                    "model": self.model, "max_tokens": 4096, "temperature": temperature,
                    "system": system, "messages": [{"role": "user", "content": user}],
                }, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
                return "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text").strip()

            if p == "gemini":
                d = self._post(f"{self.base_url}/v1beta/models/{self.model}:generateContent", {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"temperature": temperature},
                }, {"x-goog-api-key": self.api_key})
                return "".join(x.get("text", "") for x in d["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"{p}: 예상치 못한 응답 형식: {e}") from e


LocalLLMClient = LLMClient  # 하위 호환


def split_text(text: str, max_chars: int) -> list[str]:
    """줄/문장 경계를 최대한 유지하며 max_chars 이하로 분할."""
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        # 한 줄이 너무 길면 강제로 자른다
        while len(line) > max_chars:
            if cur:
                chunks.append("\n".join(cur)); cur, cur_len = [], 0
            chunks.append(line[:max_chars]); line = line[max_chars:]
        if cur_len + len(line) + 1 > max_chars and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def summarize(text: str, client: LLMClient | None = None, chunk_chars: int = 6000, log=None) -> str:
    """전사본 요약. chunk_chars(글자 수)를 넘으면 구간 요약 → 병합 요약(map-reduce)."""
    text = text.strip()
    if not text:
        raise ValueError("빈 전사본")
    client = client or LLMClient()
    log = log or (lambda *_: None)

    if len(text) <= chunk_chars:
        return client.chat(FINAL_PROMPT.format(text=text))

    chunks = split_text(text, chunk_chars)
    partials = []
    for i, c in enumerate(chunks, 1):
        log(f"구간 요약 {i}/{len(chunks)}")
        partials.append(f"[구간 {i}]\n" + client.chat(CHUNK_PROMPT.format(text=c)))
    merged = "\n\n".join(partials)
    # 구간 요약본 자체가 너무 길면 한 번 더 줄인다
    while len(merged) > chunk_chars:
        log("구간 요약 재압축")
        sub = split_text(merged, chunk_chars)
        if len(sub) == 1:
            break
        merged = "\n\n".join(client.chat(CHUNK_PROMPT.format(text=s)) for s in sub)
    log("최종 병합 요약")
    return client.chat(MERGE_PROMPT.format(text=merged))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LLM으로 전사본 요약")
    p.add_argument("input", help="전사본 텍스트 파일 (- 이면 stdin)")
    p.add_argument("-o", "--output", help="결과 저장 경로 (기본: stdout)")
    p.add_argument("--provider", choices=list(PROVIDERS)); p.add_argument("--model")
    p.add_argument("--base-url"); p.add_argument("--api-key")
    p.add_argument("--chunk-chars", type=int, default=6000, help="이 글자 수 초과 시 분할 요약 (모델 컨텍스트에 맞춰 조정)")
    a = p.parse_args(argv)

    text = sys.stdin.read() if a.input == "-" else open(a.input, encoding="utf-8").read()
    try:
        client = LLMClient(a.provider, a.model, a.base_url, a.api_key)
        out = summarize(text, client, a.chunk_chars, log=lambda m: print(m, file=sys.stderr))
    except (LLMError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(out + "\n")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
