# VLPP: Vision Language Coverage Path Planner for Robotic Visual Inspection
A locally deployable, agentic framework for human-robot collaborative visual inspection (VI). Operators request and refine inspection tasks in natural language, and a fine-tuned compact vision-language model (VLM) generates coverage paths as waypoints over the object under inspection.

<br/>

<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/engine_cover.png">
</p>

<br/>
<br/>

## What is it?

Industrial visual inspection usually depends on expert-programmed coverage paths for each new part. Cloud-hosted foundation models could close this gap, but they are unsuitable for companies that cannot share proprietary data.

VLPP is a locally deployable alternative:

- **Coverage path planning VLM:** VLPP models fine-tuned from Qwen3.5 (0.8B and 2B). It generates inspection waypoints from instruction, and image.
- **Agentic framework:** a coordinator agent interprets operator requests, triggers the VLPP planner and the robot controls.
- **Robot control and safety:** the scene is captured and meshed into a collision scene (shown in green in RViz). Targets that are near collision or unreachable are filtered out before execution.
- **Local deployment:** all models run on a single local GPU, so no data leaves your hardware.

The framework is robot- and object-agnostic. It was validated in simulation and on a real Franka Research 3 robot with objects of varying shapes and sizes.

## Models

| Model | Purpose |
|---|---|
| VLPP-0.8B | Specialized coverage path planning |
| VLPP-2B | Specialized coverage path planning |
| VLPP-Gen-0.8B | Generalized: keeps general and agentic abilities |
| VLPP-Gen-2B | Generalized: keeps general and agentic abilities |

The specialized models give the highest path accuracy. The Gen variants retains more of the base model's general capabilities.

Weights and Dataset: (Will be released on Hugging Face after the manuscript is accepted)


## Results

On a real-world benchmark of 22 objects and 291 tasks, compared against two base models and three open-source models of up to 748B parameters:

- Correct path pattern in over 99% of cases.
- Up to 87% of waypoints within 10 px of the ground truth.
- 5 to 25 times faster per prompt (2.1 to 3.6 s versus 18.7 to 53 s).
- About 98% in the coverage evaluation.

See the paper for the full tables, metric definitions and the qualitative comparison.


## Interface

The operator instructs the Agent using voice and the agent complies by doing the task. 
Use the mic. to interact with the system. You can awaken the agent by calling 'Hey Jarvis',
After which you can provide the inspection instructions.


<br/>

<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/Block_diagram_Agentic_VLPP_V2.png">
  Block diagram of the system
</p>

<br/>
<br/>



## Hardware used

-   Franka Research 3

-   Realsense D435

-   Nvidia RTX 5090 Laptop GPU (24GB)

## Software used

-   ROS Jazzy

-   Gazebo Harmonic

-   Rviz-Moveit2

-   Jupyter notebook to run script.

-   Software written in Python.

## Test images


<br/>

<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/black_connector.jpg">
  Connector with wire inspection
</p>

<br/>
<br/>


<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/black_seat.jpg">
  Black stool inspection
</p>

<br/>
<br/>


<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/car_bonnet.jpg">
  Car bonnet inspection
</p>

<br/>
<br/>


<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/car_windshield.png">
  Car windshield inspection
</p>

<br/>
<br/>


<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/laptop.jpg">
  Multi-object inspection
</p>

<br/>
<br/>


<p align="Center">
  <img src="Demo%20Videos%20and%20Images/images/engine_block_full.png">
  Engine block inspection
</p>

<br/>
<br/>


## Videos

<br/>

**Note:** Please try a different web browser if the videos fail to playback.

<br/>

**Yellow bench inspection**

https://github.com/user-attachments/assets/c212c7e9-c0ac-4766-a4ca-3674650c2b41



**Dummy roll inspection**

https://github.com/user-attachments/assets/8fa80032-9c3d-48e9-9943-204344ec5776



**Black stool inspection**

https://github.com/user-attachments/assets/26f75d7e-49b5-4b3f-86ca-cb3d8d81f95d



**Car roof inspection**

https://github.com/user-attachments/assets/4e147dc8-4201-4303-924d-9f101cc3650f


**Crankshaft inspection**


https://github.com/user-attachments/assets/3789f704-3015-46ba-b473-d17e525d88b5



**Engine block inspection**


https://github.com/user-attachments/assets/5585e788-315c-46a4-bdec-7c6f3fc29783



**Engine cover inspection**


https://github.com/user-attachments/assets/417f4090-f798-4414-bccc-c9684579d1cf




**Note:** Please check the Demo Videos and Images directory for more videos.

<br/>


## Limitations

- Coverage depends on the SAM 3 mask. A partial mask can leave parts of the surface uncovered.
- Reflective and transparent objects degrade depth sensing, which affects robot target generation even when the waypoints are correct.
- Generation is stochastic. With vague instructions, the model may choose different coverage patterns for the same object.
- Training used simulated and code-generated data, so performance on real data may be lower than in simulation.




