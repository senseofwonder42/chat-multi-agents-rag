"""Utility to load system prompts from Jinja templates."""

import os
from pathlib import Path
from jinja2 import Environment, FileSystemLoader

# Assuming `prompts` is located at `chat_multi_agents_rag/prompts`
PROMPTS_DIR = Path(__file__).parent

# Setup Jinja Environment
_jinja_env = Environment(
    loader=FileSystemLoader(str(PROMPTS_DIR)),
    autoescape=False,  # Useful for markdown/code prompts
)

def load_prompt(template_name: str, **kwargs: str | bool | int) -> str:
    """Load a Jinja template from the prompts directory and render it.

    Args:
        template_name: The name of the file, e.g., 'coder_system.jinja'.
        **kwargs: Context variables to pass into the template.

    Returns:
        The rendered prompt string.
    """
    template = _jinja_env.get_template(template_name)
    return template.render(**kwargs)
