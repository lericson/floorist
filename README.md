# Floorist

In this work, we tackle the challenge of predicting partially observed indoor
environments using sensor data by learning from a collection of floor plans. A
virtual robot is tasked with navigating between a set of waypoints in each
floor plan, and its occupancy grid is stored regularly as it traverses. From
this, our proposed model Floorist, an attention-based autoregressive model, is
able to learn the implicit rules of floor plans in spite of the path-dependency
and realistic sensor model. The effectiveness of the model is validated through
quantitative evaluations of predicted information gain in frontier-based
autonomous exploration, demonstrating significant improvements over
non-predictive and traditional dense prediction methods. Finally, applicability
in real-world scenarios is shown by integrating with an off-the-shelf floor
plan mapping solution and providing completions of a novel indoor environment.

Visit the [project website](https://lericson.se/floorist/).

## Dependencies, requirements files

Floorist was developed on a Python 3.11 stack. We recommend using `pyenv` or
similar to install a Python 3.11.x interpreter, then create a virtualenv.

`requirements.txt` are the high-level package requirements, you can choose to
install this by `./env/bin/pip install -r ./requirements.txt` and allow pip to
decide what subdependencies to install; or you can choose to use the file
`./requirements-snapshot.txt` which is a full snapshot of the versions we used.

