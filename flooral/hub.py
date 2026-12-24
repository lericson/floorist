"""Save and load flooral models in Hugging Face Hub layout, as floorist.hub.

    python -m flooral.hub --model=flooral --training.model_filename=model.pt OUT_DIR
"""

from floorist import hub
from floorist.hub import CONFIG_NAME, WEIGHTS_NAME, from_pretrained, save_pretrained

from . import train as _train  # Registers the "flooral" model kind.

__all__ = ['CONFIG_NAME', 'WEIGHTS_NAME', 'from_pretrained', 'save_pretrained', 'main']

main = hub.main

if __name__ == '__main__':
    main()
