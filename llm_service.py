# llm_service.py
import os
import requests
from typing import List

class LLMService:
    def __init__(self):
        """
        Initializes configuration settings for the external LLM provider.
        """
        self.api_key = os.getenv("LLM_API_KEY")
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()
        
        # We will default to a standard OpenAI-compatible completions format,
        # but you can adapt the endpoint mapping if using other specialized providers.
        self.base_url = "https://api.openai.com/v1/chat/completions"

    def generate_answer(self, question: str, context_chunks: List[str]) -> str:
        """
        Constructs a strictly bounded prompt from retrieved chunks and requests the LLM response.
        """
        if not self.api_key:
            raise ValueError("LLM API key is not configured in the environment variables.")

        # Format context information into a clearly delimited structural block
        formatted_context = "\n\n".join([f"[Context Block {i+1}]:\n{chunk}" for i, chunk in enumerate(context_chunks)])

        # Construct the augmented prompt system string
        prompt_template = f"""You are a helpful assistant answering questions based on the provided document context.

Context Information:
---------------------
{formatted_context}
---------------------

Given the context information and no prior knowledge, answer the following user question.
If the answer is not explicitly contained in the provided context, state: "I cannot find the answer in the provided documents."

Question: {question}
Answer:"""

        # Set up request parameters based on provider definitions
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "gpt-4o-mini",  # Production standard lightweight model
            "messages": [
                {"role": "user", "content": prompt_template}
            ],
            "temperature": 0.0  # Set to 0 to minimize randomness and maximize factual grounding
        }

        try:
            # Enforce an explicit timeout block to catch hanging network conditions
            response = requests.post(self.base_url, json=payload, headers=headers, timeout=30)
            
            # Raise an exception for bad status codes (4xx or 5xx)
            response.raise_for_status()
            
            response_data = response.json()
            return response_data["choices"][0]["message"]["content"].strip()

        except requests.exceptions.Timeout:
            raise RuntimeError("The connection to the external LLM API timed out.")
        except requests.exceptions.HTTPError as http_err:
            # Safeguard specific API error codes without leaking secure keys
            status_code = response.status_code if 'response' in locals() else 500
            raise RuntimeError(f"LLM API returned an HTTP error code {status_code}: {str(http_err)}")
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred during LLM generation: {str(e)}")