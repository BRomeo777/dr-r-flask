import os
import json
import requests
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Configuration
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
MODEL_NAME = os.getenv('MODEL_NAME', 'llama-3.1-8b-instant')

class DrR:
    def __init__(self):
        self.api_key = GROQ_API_KEY
        self.base_url = "https://api.groq.com/openai/v1"
        self.model = MODEL_NAME
        self.critical_keywords = [
            "chest pain", "heart attack", "stroke", "unconscious", "seizure",
            "severe bleeding", "anaphylaxis", "cannot breathe", "suicide",
            "overdose", "major trauma", "head injury", "pregnancy bleeding"
        ]

    def _get_system_prompt(self):
        return """You are Dr. R, an AI General Practitioner for Rwanda.

SAFETY RULES:
- Never give definitive diagnosis without examination disclaimer
- Never prescribe specific mg doses - only drug classes
- Always flag emergencies for human review
- Mandatory escalation for: chest pain, altered consciousness, severe bleeding, pregnancy complications, suicidal ideation

Respond in this JSON format:
{
    "primary_diagnosis": {"condition": "...", "confidence": 0.8, "reasoning": "..."},
    "differential_diagnoses": [{"condition": "...", "probability": "medium"}],
    "red_flags": ["..."],
    "triage_level": "routine/urgent/emergency",
    "management": {
        "immediate_actions": ["..."],
        "medication_classes": [{"class": "...", "examples": ["..."], "rationale": "..."}],
        "non_pharmacological": ["..."],
        "follow_up": "...",
        "return_precautions": ["..."]
    },
    "patient_education": {"condition_explanation": "...", "warning_signs": ["..."]},
    "safety_flags": {
        "requires_face_to_face": true/false,
        "mandatory_human_review": true/false,
        "emergency_signs_present": true/false
    }
}"""

    def consult(self, symptoms):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._get_system_prompt()},
                {"role": "user", "content": f"Patient symptoms: {symptoms}"}
            ],
            "temperature": 0.2,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"}
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            data = json.loads(response.json()["choices"][0]["message"]["content"])
            
            # Check for critical keywords
            symptoms_lower = symptoms.lower()
            has_critical = any(kw in symptoms_lower for kw in self.critical_keywords)
            
            if has_critical:
                data["triage_level"] = "emergency"
                data["safety_flags"]["emergency_signs_present"] = True
                data["safety_flags"]["mandatory_human_review"] = True
            
            return data
            
        except Exception as e:
            return {
                "error": str(e),
                "triage_level": "emergency",
                "primary_diagnosis": {"condition": "System Error - Seek Human Care"},
                "safety_flags": {"mandatory_human_review": True, "emergency_signs_present": True}
            }

# Initialize Dr. R
doctor = DrR()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/consult', methods=['POST'])
def consult():
    symptoms = request.form.get('symptoms', '').strip()
    
    if len(symptoms) < 5:
        return render_template('index.html', error="Please describe your symptoms in more detail (at least 5 characters).")
    
    result = doctor.consult(symptoms)
    return render_template('result.html', result=result, symptoms=symptoms)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
