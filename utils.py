
from os import path
import yaml
from pathlib import Path
from pprint import pprint

CONFIG = None

def load_config(config_path: Path | str = "./config/config.yaml") -> dict:
    """加载yaml格式的配置文件,返回字典格式"""
    global CONFIG
    if CONFIG is None:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"配置文件不存在：{config_file.absolute()}")
        with open(str(config_file), "r", encoding="utf-8") as f:
            CONFIG = yaml.safe_load(f)
    return CONFIG


def main():
    config = load_config("./config/config.yaml")
    pprint(config)


if __name__ == "__main__":
    main()