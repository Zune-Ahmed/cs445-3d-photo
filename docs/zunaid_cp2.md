# CP2 - Parallax Warping

## Implementation

For CP2, I kept the same `render_parallax_frame()` function from CP1, but changed how pixels are placed after warping. In CP1, I rounded the shifted coordinates to integers. That worked for the rectangle test, but it also meant smaller shifts would just snap pixels to one position.

Now I use the fractional coordinates and spread each pixel across the four neighboring positions. I calculate the weights based on how close the new position is to each pixel. I still use the Z-buffer, so when different depths overlap, the closer pixels are kept. I do this in two passes: one to find the closest depth at each location, and another to combine the colors.

I also added `make_camera_shifts()` to generate a side-to-side movement. The first and last shifts are both zero, so we can use it for a looping animation later.

## Testing

I kept the three CP1 tests and added three more for CP2. The new tests check that a closer pixel wins when two pixels overlap, that a half-pixel shift mixes neighboring colors, and that the camera shifts move in both directions before returning to zero.

I also tried the code on `person.jpg` using Akshar's saved refined depth map. I resized the photo to match the depth map and shifted it 15.5 pixels horizontally. The hole mask marked the missing regions around the subject and some smaller gaps along the depth boundaries.

## Results

![CP2 Parallax Demo](figures/cp2_parallax_person.png)

## Limitations

This is still forward warping with relative depth, not a real 3D camera model. The new method handles fractional shifts better, but it can still leave holes near sharp depth changes, especially around thin parts of the subject. I haven't filled those holes here because that is part of Alexander's inpainting module.

For CP3, I'll connect this to the other modules and test the full pipeline.
