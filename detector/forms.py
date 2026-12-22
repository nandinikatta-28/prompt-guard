from django import forms
from django.conf import settings


class LockableRadioSelect(forms.RadioSelect):
    """Radio buttons where locked choices are shown but disabled."""

    def create_option(self, name, value, label, selected, index, subindex=None, attrs=None):
        option = super().create_option(name, value, label, selected, index, subindex, attrs)
        if str(value) in settings.PG_LOCKED_LLMS:
            option["attrs"]["disabled"] = True
            option["attrs"]["aria-disabled"] = "true"
        return option


class PromptForm(forms.Form):
    llm = forms.ChoiceField(
        choices=[(k, v["label"]) for k, v in settings.PG_LLMS.items()],
        initial="phi3",
        widget=LockableRadioSelect,
        label="Select target LLM",
    )
    prompt = forms.CharField(
        max_length=settings.PG_MAX_PROMPT_CHARS,
        widget=forms.Textarea(attrs={
            "rows": 4,
            "placeholder": "Type your prompt here, e.g. Explain what cloud computing is.",
            "maxlength": settings.PG_MAX_PROMPT_CHARS,
        }),
        label="Enter your prompt",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # If a locked model was submitted (e.g. by editing the page), remember it for the
        # error message but re-render the form with the default model selected, because a
        # disabled radio button cannot be submitted again.
        self._locked_choice = None
        if self.is_bound and self.data.get("llm") in settings.PG_LOCKED_LLMS:
            self._locked_choice = self.data.get("llm")
            data = self.data.copy()
            data["llm"] = self.fields["llm"].initial
            self.data = data

    def clean(self):
        cleaned = super().clean()
        if self._locked_choice:
            self.add_error("llm", "This model is locked and cannot be used right now.")
        return cleaned

    def clean_llm(self):
        llm = self.cleaned_data["llm"]
        if llm in settings.PG_LOCKED_LLMS:
            raise forms.ValidationError("This model is locked and cannot be used right now.")
        return llm

    def clean_prompt(self):
        text = self.cleaned_data["prompt"].strip()
        if not text:
            raise forms.ValidationError("Please type a prompt.")
        return text
