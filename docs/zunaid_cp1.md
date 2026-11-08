# CP1 - Basic Parallax Rendering

## Implementation

For CP1, I implemented forward warping using the depth map. I'm using normalized depth values, where 1 represents the closest pixels and 0 represents the farthest. The closer a pixel is, the more it shifts when the camera moves. For now, I'm just scaling the camera shift by the depth value instead of using actual 3D camera geometry.

I used a Z-buffer to handle overlapping pixels. If two pixels end up at the same location, I compare their depth values and keep the closer one. I also made a hole mask that marks pixels where nothing was written after warping. These are the areas that will need inpainting later.

## Testing

I started with a simple synthetic image instead of using a real depth map, since the depth estimation part is being worked on separately. The image has an orange rectangle on a blue background, with the rectangle assigned a depth of 1 and the background a depth of 0.

I shifted the foreground 30 pixels to the right. The rectangle moved as expected, but it left an empty region on its left side. That region was 30 pixels wide and 100 pixels tall, so the hole mask should contain 3,000 missing pixels.

I also ran three tests to check zero movement, horizontal movement, and vertical movement. All three passed.

## Results

![CP1 Parallax Demo](../outputs/cp1_parallax_demo.png)

The warped image shows the rectangle shifted to the right while the background remains unchanged. The missing pixels show up in pink, and the hole mask identifies the same area in white.

## Limitations

Right now, I'm rounding the new pixel coordinates to integers, so the warping is fairly basic. This works for the synthetic image, but with a real depth map, I expect more gaps and uneven edges because neighboring pixels can move by different amounts.

The code also doesn't fill the missing background. For now, I just return the hole mask so Alexander's inpainting code can handle that part later.

For CP2, I'll test the warping with actual predicted depth maps and work on making the movement smoother.