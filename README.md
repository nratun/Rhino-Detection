# UAV Rhino Detection Research
[Want to view the project presentation? Click here](https://docs.google.com/presentation/d/1n-6GC3o0r4n39Tlwi8sSYa3X9ekeJ-vmAGNaMyjMWEI/edit?usp=sharing)

### Project Outline
**Client:** LabWare

**Task:** Utilize drone surveillance to track & identify rhinos in real-time to reduce manual labor

### Research & Planning
**Considerations:** Should the tracking model run on the drone or the laptop?
- Running on the drone: Would require a processor on the drone itself (costly, but portable)
- Running on the laptop: Requires a video transmitter, but leverages more powerful laptop hardware

**Conclusion:** have the tracking model work from the laptop, use a video transmitter on the drone

### Developing & Gathering Necessary Tools
- Used YOLO, an object detection and computer vision model
    - Although YOLO is quick and accurate, it needs training data for fine-tuning

**Limitations:**
- Pre-trained models are inaccurate for the specific use case (detecting rhinos from an overhead/top-down view)
- Labeled images of rhinos are very limited (especially rhino content from an aerial perspective)
- Almost all existing aerial rhino footage is watermarked or requires paid access
- Of the available videos/images on line, majority of them are low resolution

**Workarounds:**
- Gathered as much aerial video footage of rhinos as possible
- Upscaled low-resolution video footage using [Video2x](https://github.com/k4yt3x/video2x), a machine learning based video upscaler
- Normalized video resolution, size, and fps for preprocessing using [HandBrake](https://handbrake.fr/), an open source video transcoder
- Manually labeled videos using [Label Studio](https://labelstud.io/), an an open-source data labeling platform

### Resolution
- The model works, but lack of quality content prevents good results
- Training was time consuming & required powerful hardware
- Compared the rhino model results to pre labeled, quality human drone footage from an existing database
    - The pre labeled human drone content was more abundant and at higher resolution
    - Using the same model & parameters for both rhinos & humans, the model performed much better with the pre-labeled human content

### Future Considerations
- Access to pre-labeled databases that have quality rhino content would be effective in training the model
- If no databases are available, manually recording the rhino content with a high-quality camera is an alternative
    - Would require time and resources to label the content, but would provide more tailored/customized data
- Need more funds to purchase proper equipment & hardware