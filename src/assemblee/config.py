"""Configuration d'un univers, lue depuis l'environnement et le fichier .env."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres d'un univers. Chaque champ correspond à une variable d'environnement."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    universe_id: str = "univers-1"
    seed: int = 42

    llm_provider: Literal["mistral", "fake"] = "mistral"
    llm_model: str = "mistral-small-latest"
    llm_temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    llm_max_tokens: int = Field(default=400, gt=0)
    max_llm_calls: int = Field(default=200, ge=0)
    mistral_api_key: SecretStr | None = None

    database_url: str = (
        "postgresql+psycopg://assemblee:assemblee@localhost:5432/assemblee"
    )

    world_dir: Path = Path("monde")
    # Identifiants de lois séparés par des virgules ; vide = toutes les lois.
    laws: Annotated[list[str], NoDecode] = []

    @field_validator("laws", mode="before")
    @classmethod
    def _split_laws(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def _require_api_key(self) -> "Settings":
        if self.llm_provider == "mistral" and not self.mistral_api_key:
            raise ValueError(
                "MISTRAL_API_KEY est obligatoire quand LLM_PROVIDER=mistral"
            )
        return self


def get_settings(env_file: str | Path | None = ".env") -> Settings:
    """Construit la configuration ; env_file=None ignore le fichier .env (tests)."""
    return Settings(_env_file=env_file)
