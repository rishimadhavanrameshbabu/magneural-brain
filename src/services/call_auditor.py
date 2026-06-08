import os
from groq import Groq
import json

class CallAuditor:
    def __init__(self):
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.transcription_model = "whisper-large-v3"
        # Using a model good at reasoning for the evaluation
        self.evaluation_model = "llama3-70b-8192"

    def transcribe_audio(self, audio_file_path: str) -> str:
        """
        Transcribe an audio file using Groq's Whisper endpoint.
        """
        try:
            with open(audio_file_path, "rb") as file:
                transcription = self.groq_client.audio.transcriptions.create(
                  file=(audio_file_path, file.read()),
                  model=self.transcription_model,
                )
            return transcription.text
        except Exception as e:
            print(f"Error transcribing audio: {e}")
            return ""

    def evaluate_transcript(self, transcript: str) -> dict:
        """
        Evaluate a call transcript based on the 6 predefined feedback metrics.
        Returns a dictionary with the results.
        """
        prompt = f"""
You are an expert Admissions Counselor Evaluator. Your job is to analyze the transcript of a call between a school counselor and a prospective parent/student.
Evaluate the call on the following 6 metrics. For each, provide a score from 1-10 and a brief justification (1-2 sentences).

1. Greeting & Introduction: Did they introduce themselves and the school properly?
2. Empathy & Tone: Were they polite, patient, and professional?
3. Objection Handling: How well were concerns (fees, distance, etc.) addressed?
4. Information Accuracy: Did they provide clear and correct details?
5. Call to Action: Did they guide the prospect on next steps (e.g., campus visit, registration)?
6. Overall Sentiment: Must be exactly one of: "Positive", "Neutral", "Negative".

Respond ONLY with a valid JSON object in the following format:
{{
  "metrics": {{
    "greeting": {{"score": 8, "reason": "..."}},
    "empathy": {{"score": 9, "reason": "..."}},
    "objection_handling": {{"score": 7, "reason": "..."}},
    "information_accuracy": {{"score": 9, "reason": "..."}},
    "call_to_action": {{"score": 8, "reason": "..."}}
  }},
  "overall_sentiment": "Positive"
}}

Transcript:
"{transcript}"
"""
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.evaluation_model,
                response_format={"type": "json_object"}
            )
            reply = chat_completion.choices[0].message.content
            return json.loads(reply)
        except Exception as e:
            print(f"Error evaluating transcript: {e}")
            return {
                "metrics": {},
                "overall_sentiment": "Neutral",
                "error": str(e)
            }

call_auditor = CallAuditor()
