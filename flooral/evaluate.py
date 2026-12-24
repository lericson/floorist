"""Evaluate a flooral model: floorist.evaluate with the flooral model type.

    python -m flooral.evaluate --model=flooral --training.model_filename=model.pt PATH...
"""

from floorist import evaluate

from . import train as _train  # Registers the "flooral" model kind.

main = evaluate.main

if __name__ == '__main__':
    main()
