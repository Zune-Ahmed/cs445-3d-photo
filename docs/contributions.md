
# CS445 Final Project - Team Contributions

## Team Members

### Zunaid - Parallax Rendering and Integration

Responsible for implementing depth-based image warping, camera movement, and combining the project modules.

Files:
- `src/parallax.py`
- `src/pipeline.py`

### Akshar - Depth Estimation

Responsible for selecting and implementing the pretrained depth estimation model, normalizing depth maps, and improving depth boundaries.

File:
- `src/depth.py`

### Nikhil - Segmentation and Portrait Mode

Responsible for identifying foreground subjects, creating masks, implementing depth-dependent blur, and improving boundaries.

Files:
- `src/segmentation.py`
- `src/portrait.py`

### Alexander - Inpainting and Animation

Responsible for filling missing pixels after warping, improving reconstructed backgrounds, and exporting the final animations.

Files:
- `src/inpaint.py`
- `src/video.py`

## Checkpoint Schedule

| Checkpoint | Deadline | Deliverable |
|---|---|---|
| CP0 | October 30 | Repository, proposal, and interfaces |
| CP1 | November 5 | Initial working modules |
| CP2 | November 12 | Portrait mode and parallax improvements |
| CP3 | November 18 | First complete pipeline |
| CP4 | November 20 | Feature lock and initial comparisons |
| CP5 | December 3 | Final evaluation and report |
| CP6 | December 5 | Final submission-ready project |

## Integration Rules

Each member is responsible for:
1. Implementing their assigned module.
2. Writing basic tests.
3. Documenting their implementation.
4. Opening pull requests for review.
5. Reviewing the other three members' code.
6. Helping with integration and the final report.

All changes to main require approval from the other three members.

The internal completion deadline is December 5, 2026.
