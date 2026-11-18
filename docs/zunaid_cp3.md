# CP3 - Full Pipeline Integration

## Implementation

For CP3, I connected the modules that everyone worked on separately. The pipeline loads a photo, gets a depth map, makes the subject mask, and renders the portrait image. I used Nikhil's depth-aware portrait function this time instead of the basic blur from CP1. Then I pass the depth map and mask to my parallax function from CP2.

The warped frames still have missing pixels, so I pass the hole mask to Alexander's inpainting code. I also added an option to use his background plate method. Once the frames are filled, I use his video exporter to save the animation as an MP4. I kept the RGB images as `uint8` and the depth maps as `float32`, with 1 meaning near and 0 meaning far.

I added a command-line runner so we can choose the input photo, focus point, number of frames, shift, and inpainting method without editing the code each time. It can also load a saved depth map, which is useful for testing without running Akshar's model again.

## Testing

I added tests using a small synthetic image and a saved depth map. These check that the depth file loads correctly and that the full pipeline saves the images, hole masks, frames, and video. I also tested both the regular inpainting method and the background plate option.

I tested the pipeline on `person.jpg` using Akshar's saved refined depth map. I used a focus point on the person's head so the mask selects the person instead of the backpack or nearby objects.

## Results

![CP3 Pipeline Demo](figures/cp3_person.png)

The output includes the original photo, depth map, subject mask, portrait result, and a frame from the parallax animation. The separate frame and hole-mask files make it easier to see where the inpainting is being used.

## Limitations

The parallax still uses relative depth rather than actual camera geometry, and the missing background has to be estimated. Larger shifts can leave visible artifacts near subject boundaries. The quality also depends on the focus point and how accurate the depth map is.

I still need to test the full pipeline using live depth estimation and compare more images before we finish the project.
