"""Build randomized L2 scenes with the supplied defect models."""
from defect_models import DEFECT_MODELS, add_defect_assets, add_defect_object
from scene_objects import OBJECT_POSITIONS, add_scene_objects

OBJECTS = (*OBJECT_POSITIONS, *DEFECT_MODELS)
DESTINATIONS = {name: "red" if name in DEFECT_MODELS else "blue" for name in OBJECTS}


def add_mixed_objects(assets, world, paper_top, selection, *, include_normal=True):
    if include_normal:
        add_scene_objects(assets, world, paper_top, selection)
        cube = world.find("body[@name='wood_cube']/geom[@name='wood_cube']")
        cube.set("conaffinity", "7")
    add_defect_assets(assets)
    for name in DEFECT_MODELS:
        # Reset scatters the objects before the simulation begins stepping.
        add_defect_object(assets, world, name, x=0.2, y=0.0, paper_top=paper_top)
