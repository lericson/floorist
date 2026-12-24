"""Evaluate a flooral model: floorist.evaluate with the flooral model type.

    python -m flooral.evaluate --training.model_filename=model.pt PATH...
"""

from floorist import evaluate

from .train import flooral_args  # Also registers the "flooral" model kind.


def main(args=None) -> None:
    evaluate.main(flooral_args(args))

if __name__ == '__main__':
    main()
