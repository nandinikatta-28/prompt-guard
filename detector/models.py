from django.db import models


class PromptLog(models.Model):
    """One row per prompt checked on the website (stored in SQLite)."""

    DECISIONS = [("SAFE", "Safe"), ("MALICIOUS", "Malicious")]

    created_at = models.DateTimeField(auto_now_add=True)
    prompt = models.TextField()
    target_llm = models.CharField(max_length=20)
    decision = models.CharField(max_length=10, choices=DECISIONS)
    detection_path = models.CharField(max_length=60)
    lgbm_prob = models.FloatField()
    deberta_prob = models.FloatField(null=True, blank=True)
    deberta_invoked = models.BooleanField(default=False)
    detection_ms = models.FloatField()
    llm_response = models.TextField(blank=True)
    llm_seconds = models.FloatField(null=True, blank=True)
    llm_error = models.CharField(max_length=300, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M} {self.decision}: {self.prompt[:40]}"

    @property
    def allowed(self):
        return self.decision == "SAFE"
