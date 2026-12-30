"""Sample a flooral model's predictions into dataset sidecars, for eval_ig:
floorist.write_predictions with the flooral model type.

    python -m flooral.write_predictions --training.model_filename=model.pt PATH...
"""

from floorist import write_predictions

from .train import flooral_args  # Also registers the "flooral" model kind.


def main(args=None) -> None:
    write_predictions.main(flooral_args(args))

if __name__ == '__main__':
    main()
