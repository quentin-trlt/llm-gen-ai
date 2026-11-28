"""Provider adapters; retrieval and generation code do not depend on vendor SDKs."""
import json
from typing import Protocol
from urllib.request import Request, urlopen

from . import config


class Provider(Protocol):
    embedding_id: str
    model: str

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]: ...
    def generate(self, system: str, prompt: str, temperature: float = 0) -> str: ...


class Ollama:
    def __init__(self):
        self.model = config.setting("OLLAMA_MODEL")
        self.embedding_model = config.setting("OLLAMA_EMBED_MODEL")
        self.url = config.setting("OLLAMA_BASE_URL").rstrip("/")
        self.embedding_id = f"ollama:{self.url}:{self.embedding_model}"

    def _post(self, endpoint, body):
        request = Request(self.url + endpoint, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    def embed(self, texts, *, query=False):
        result = self._post("/api/embed", {
            "model": self.embedding_model, "input": texts, "truncate": False
        })
        return result["embeddings"]

    def generate(self, system, prompt, temperature=0):
        result = self._post("/api/chat", {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "options": {"temperature": temperature},
        })
        return result["message"]["content"]


class Vertex:
    def __init__(self):
        from google import genai

        self.model = config.setting("VERTEX_MODEL")
        self.embedding_model = config.setting("VERTEX_EMBED_MODEL")
        self.project = config.setting("VERTEX_PROJECT_ID")
        self.location = config.setting("VERTEX_LOCATION")
        self.client = genai.Client(vertexai=True, project=self.project, location=self.location)
        self.embedding_id = (
            f"vertex:{self.project}:{self.location}:{self.embedding_model}"
        )

    def embed(self, texts, *, query=False):
        from google.genai import types

        vectors = []
        task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
        for text in texts:
            result = self.client.models.embed_content(
                model=self.embedding_model,
                contents=text,
                config=types.EmbedContentConfig(task_type=task),
            )
            vectors.append(list(result.embeddings[0].values))
        return vectors

    def generate(self, system, prompt, temperature=0):
        from google.genai import types

        result = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=temperature
            ),
        )
        if not result.text:
            raise ValueError("Vertex returned no text; inspect model access or response filtering")
        return result.text


def get_provider():
    return Ollama() if config.provider_name() == "ollama" else Vertex()
