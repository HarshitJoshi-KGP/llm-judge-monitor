"""
Simple load test for the evaluation endpoint.
Run: locust -f scripts/locustfile.py --host http://localhost:8000
"""

from locust import HttpUser, task, between
import random

SAMPLES = [
    ("What is AI?", "Artificial Intelligence is the simulation of human intelligence by machines."),
    ("Capital of Italy?", "Rome."),
    ("2+2?", "4"),
    ("Explain gravity.", "Gravity attracts masses toward each other."),
]


class JudgeUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task
    def evaluate(self):
        inp, out = random.choice(SAMPLES)
        self.client.post(
            "/api/v1/evaluate",
            json={
                "input_text": inp,
                "output_text": out,
                "use_hierarchy": True,
                "task_type": "qa",
            },
        )
