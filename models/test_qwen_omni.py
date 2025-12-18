"""
Test file for Qwen2.5-Omni-3B model using GGUF format with llama.cpp
"""
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
import torch
from PIL import Image
import os
import base64
from io import BytesIO
import atexit

class TestQwenOmni:
    def __init__(self, device=None):
        """
        Initialize Qwen2.5-Omni model using llama.cpp
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Local GGUF directory (contains model + mmproj). Allow override via env.
        model_path = os.environ.get(
            "QWEN_OMNI_GGUF_DIR",
            "/playpen-shared/ruichen/projects/AR/model/Qwen2.5-Omni-3B-GGUF/Qwen2.5-Omni-3B-GGUF",
        )
        model_file = os.environ.get("QWEN_OMNI_GGUF", "Qwen2.5-Omni-3B-Q4_K_M.gguf")
        
        # Initialize llama.cpp with vision support
        self.chat_handler = Llava15ChatHandler(
            clip_model_path=f"{model_path}/mmproj-F16.gguf",
        )

        # Use Q4_K_M for good balance of speed and quality
        # n_ctx raised to match the training context (32768) to avoid capacity warnings
        self.model = Llama(
            model_path=f"{model_path}/{model_file}",
            chat_handler=self.chat_handler,
            n_ctx=32768,
            n_gpu_layers=-1,  # Use all GPU layers
            verbose=False,
        )

        # Ensure proper teardown to avoid NoneType callable errors on interpreter exit
        atexit.register(self.model.close)

    def get_image_path_from_video(self, video_path):
        """Extract image path from video path"""
        image_folder = video_path.replace("/video/", "/images/").replace(".mp4", "/")
        if os.path.exists(image_folder):
            images = os.listdir(image_folder)
            if images:
                return os.path.join(image_folder, images[-1])
        return None

    @torch.no_grad()
    def generate(self, image_or_video, question, max_new_tokens=256, planning=False, 
                 tg=False, rm_critique=False, rm_feedback=False, hp_h2m=False):
        """
        Generate response for image/video and question
        
        Args:
            image_or_video: Path to image or video file
            question: Question to ask about the image/video
            max_new_tokens: Maximum number of tokens to generate
            planning: Whether this is a planning task
            tg: Temporal grounding flag
            rm_critique: Reward model critique flag
            rm_feedback: Reward model feedback flag
            hp_h2m: Hierarchical planning flag
        """
        # Handle video input by extracting last frame
        if not image_or_video.endswith(('.jpg', '.jpeg', '.png')):
            image_path = self.get_image_path_from_video(image_or_video)
            if image_path is None:
                print(f"Could not find image for video: {image_or_video}")
                return ""
        else:
            image_path = image_or_video

        # Format question based on task type
        if tg:
            question = question + " Please provide the starting second and ending second for that interval."
        elif rm_critique:
            question = f"Imagine you are the camera wearer (I) who recorded the video. Please directly answer yes or no to determine whether the task is completed or not. Question: {question} Short answer:"
        elif rm_feedback:
            question = f"Imagine you are the camera wearer (I) who recorded the video. The video contains an uncompleted task. Please identify the essential completion signals in my observations that indicate the task is not completed by me. Please directly generate the rationale as short as possible. \nQuestion: {question} \nShort Answer:"
        elif hp_h2m:
            question = f"Imagine you are the camera wearer (I) who recorded the video. Given the high-level goal (e.g., 'making dumpling') and the current progress video, you need to predict the next mid-level step (e.g., fold dumplings on a cutting board) to achieve the goal. Please directly generate the next one step as short as possible. Question: {question} Short answer:"
        else:
            question = f"Imagine you are the camera wearer (I) who recorded the video. Please directly answer the question as short as possible. Question: {question} Short answer:"

        try:
            # Create chat completion with image
            response = self.model.create_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"file://{image_path}"}},
                            {"type": "text", "text": question}
                        ]
                    }
                ],
                max_tokens=max_new_tokens,
                temperature=0.0
            )
            
            result = response['choices'][0]['message']['content']
            
        except Exception as e:
            print(f"Error generating response: {e}")
            result = ""
            
        return result

    def batch_generate(self, images, questions, max_new_tokens=256, planning=False):
        """
        Generate responses for a batch of images and questions
        Note: Batch processing may require special handling for GGUF models
        """
        outputs = []
        for image, question in zip(images, questions):
            output = self.generate(image, question, max_new_tokens, planning)
            outputs.append(output)
        return outputs


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        model = TestQwenOmni(device)
        
        # Test with a sample image (update path as needed)
        test_image = "/playpen-shared/ruichen/projects/AR/EgoThink/data/Activity/images/sample.jpg"
        test_question = "What is happening in this image?"
        
        if os.path.exists(test_image):
            response = model.generate(test_image, test_question)
            print(f"Question: {test_question}")
            print(f"Response: {response}")
        else:
            print(f"Test image not found: {test_image}")
            print("Model initialized successfully. Ready for inference.")
            
    except Exception as e:
        print(f"Error during testing: {e}")
