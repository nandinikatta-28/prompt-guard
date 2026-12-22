from django.contrib import admin

from .models import PromptLog


@admin.register(PromptLog)
class PromptLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "decision", "target_llm", "detection_path",
                    "lgbm_prob", "deberta_prob", "detection_ms", "short_prompt")
    list_filter = ("decision", "target_llm", "deberta_invoked")
    search_fields = ("prompt",)
    readonly_fields = [f.name for f in PromptLog._meta.fields]

    @admin.display(description="Prompt")
    def short_prompt(self, obj):
        return obj.prompt[:80]
