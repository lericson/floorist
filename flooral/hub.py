"""Save and load flooral models in Hugging Face Hub layout, as floorist.hub.

    python -m flooral.hub --training.model_filename=model.pt OUT_DIR
"""

from floorist import hub
from floorist.hub import CONFIG_NAME, WEIGHTS_NAME, from_pretrained, save_pretrained

from .train import flooral_args  # Also registers the "flooral" model kind.

__all__ = ['CONFIG_NAME', 'WEIGHTS_NAME', 'from_pretrained', 'save_pretrained', 'main']


def main(args=None) -> None:
    hub.main(flooral_args(args))

if __name__ == '__main__':
    main()
