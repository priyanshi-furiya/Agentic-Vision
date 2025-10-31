# Agentic Vision: A CV+LLM Interactive Perception System

This project is a Python desktop application that fuses real-time computer vision (YOLOv10, OpenCV) with a Large Language Model (Google Gemini) to create an interactive "thinking" camera.

Instead of passively showing all detected objects, this system allows you to ask natural language questions about the video feed. It then provides a text answer and **selectively highlights *only* the objects relevant to your query**.
-----

## Core Features

  * **Natural Language Interaction:** Ask questions like "What is moving?" or "Where is the bottle?"
  * **LLM-Powered Answers:** Uses Google's Gemini model to understand the scene and provide direct text answers.
  * **Selective Drawing:** The main feature. The UI remains clean until a query is made, at which point it *only* draws bounding boxes on the objects mentioned in the LLM's response.
  * **Quantitative Motion Analysis:** The system doesn't just know *if* an object is moving; it uses **Pyramidal Lucas-Kanade (PyrLK) optical flow** to calculate its average speed. This quantitative data (`avg_speed`) is fed directly to the LLM for more intelligent and nuanced answers.
  * **Hybrid Motion Detection:** Combines **MOG2 Background Subtraction** and **Optical Flow** for robust motion detection.
  * **Interactive UI:** Built with PyWebView, allowing you to toggle analysis modules (Optical Flow, Background Subtraction) in real-time.

-----

## How It Works: The Agentic Loop

This project's architecture is built on two main threads to keep the UI responsive.

1.  **Vision Thread (`video_loop`)**:

      * Runs in a separate `threading.Thread`.
      * Continuously captures frames from the webcam.
      * Runs **YOLOv10s** for object detection.
      * Runs **MOG2** and **PyrLK Optical Flow** for motion analysis.
      * It fuses all this data to create a "scene context" list (e.g., `[{'label': 'person', 'is_moving': True, 'avg_speed': 4.2}]`).
      * This thread *only* draws boxes for objects whose labels are in a `labels_to_highlight` list.

2.  **Main Thread (UI & `Api`)**:

      * Runs the PyWebView UI.
      * When you ask a question, the `Api.submit_question()` function is called.
      * **Context Generation:** It takes the "scene context" from the Vision Thread and translates it into a text prompt for the LLM (e.g., "MOVING: 1 person (moving at an avg speed of 4.2). STATIONARY: 1 cup...").
      * **LLM Query:** It sends this prompt and your question to the **Gemini LLM**.
      * **Action:** It parses the LLM's text answer (e.g., "The person is moving.") and updates the `labels_to_highlight` list to `["person"]`.

The Vision Thread immediately sees this change and starts drawing a box *only* on the person, effectively "answering" your question visually.

-----

## Tech Stack

  * **Python 3**
  * **PyWebView:** For the lightweight desktop GUI.
  * **OpenCV:** For all video capture, pre-processing, drawing, MOG2, and PyrLK Optical Flow.
  * **Ultralytics (YOLOv10s):** For real-time object detection.
  * **Google Generative AI:** For the Gemini LLM reasoning.
  * **PyTorch:** As the backend for the YOLO model.
  * **NumPy:** For high-speed numerical operations.

-----

## Setup & Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/your-username/agentic-vision.git
    cd agentic-vision
    ```

2.  **Install dependencies:**

    ```bash
    pip install pywebview opencv-python-headless ultralytics google-generativeai torch numpy
    ```

3.  **Get Your API Key:**

      * Go to [Google AI Studio](https://aistudio.google.com/) and create an API key.
      * Open `app.py`.

4.  **Add Your API Key:**

      * Find the line `GOOGLE_API_KEY = "..."` (near the top).
      * Paste your API key into the quotes.

5.  **Run the application:**

    ```bash
    python app.py
    ```

The application requires `app.py` and `index.html` (the UI file) to be in the same directory.
