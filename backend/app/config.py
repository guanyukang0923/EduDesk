"""配置只在服务启动或显式执行检查时加载。"""

from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
KNOWLEDGE_ROOT = ENV_FILE.parent / "artifacts" / "knowledge"
KNOWLEDGE_SOURCE = ENV_FILE.parent / "knowledge"


class ConfigurationError(Exception):
    """只包含字段名称，不附加原始校验输入。"""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
        frozen=True,
    )

    dashscope_api_key: SecretStr = Field(repr=False, exclude=True)
    llm_model: str = Field(min_length=1)
    llm_base_url: str
    embedding_model: str = Field(default="qwen3.7-text-embedding", min_length=1)
    embedding_dimensions: int = Field(default=1024, gt=0, le=2560)

    @field_validator("dashscope_api_key")
    @classmethod
    def check_key(cls, value: SecretStr) -> SecretStr:
        key = value.get_secret_value()
        if not key or any(c.isspace() for c in key):
            raise ValueError("invalid credential")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def check_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or any(c.isspace() for c in value)
            or url.port == 0
        ):
            raise ValueError("invalid HTTPS endpoint")
        return value.rstrip("/")

    @field_validator("embedding_dimensions")
    @classmethod
    def check_dimensions(cls, value: int, info: ValidationInfo) -> int:
        if info.data.get("embedding_model") == "qwen3.7-text-embedding" and value not in {
            256,
            512,
            768,
            1024,
            1536,
            2048,
            2560,
        }:
            raise ValueError("invalid embedding dimensions")
        return value


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        # Pydantic 的原始错误可能带整份输入。仅把错误字段名传给调用方。
        fields = sorted({str(err["loc"][0]) for err in exc.errors(include_input=False)})
        raise ConfigurationError("配置缺失或无效：" + ", ".join(fields)) from None
    except (OSError, UnicodeError):
        raise ConfigurationError("无法读取配置文件") from None
