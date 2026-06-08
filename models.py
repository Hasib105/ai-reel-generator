from pydantic import BaseModel, Field

class ReelSegment(BaseModel):
    text: str = Field(description="Short text shown ON SCREEN (max 6 words, clearly readable with natural spacing, no squished words, punchy, like a subtitle)")
    voiceover: str = Field(description="What the narrator says during this segment (can be longer than text)")
    duration: float = Field(description="Duration in seconds (e.g. 3.0)")
    animation: str = Field(description="One of: fade_in, slide_up, slide_down, zoom_in, pop, scale_bounce, shake, wave, typewriter")
    delay_before: float = Field(description="Delay before segment starts in seconds (e.g. 0.0)")

class ScriptOutput(BaseModel):
    suggested_style: str = Field(description="The chosen reel style (e.g. viral, educational, news, etc) depending on the topic.")
    hook: str = Field(description="First 3-second grabber sentence (max 10 words, must stop the scroll)")
    script: str = Field(description="Full voiceover script (spoken naturally)")
    segments: list[ReelSegment] = Field(description="Sequence of visual segments matching the script exactly.")
    caption: str = Field(description="Instagram caption (1-2 sentences, engaging)")
    hashtags: list[str] = Field(description="List of exactly 8-10 engaging hashtags")
    cta: str = Field(description="Call-to-action line (e.g. Follow for more, Comment below, etc.)")
    video_query: str = Field(description="Short image search query for background visuals (e.g. 'ancient islamic history')")
    motion_style: str = Field(description="One of: cinematic_drift, punch_zoom, smooth_parallax, energetic_sway, static_lock")
    background_style: str = Field(description="One of: neural_grid, floating_cards, code_stream, news_wall, cinematic_glow, playful_shapes, minimal_mesh")


class ImageQueryOutput(BaseModel):
    image_type: str = Field(description="Best visual type for this script, e.g. documentary photo, news photo, historical map, product screenshot, infographic, or AI generated digital art")
    query: str = Field(description="Specific online image search query generated from the finished script")


class NewsSelectionOutput(BaseModel):
    topic: str = Field(description="One specific current news topic selected for the reel")
    summary: str = Field(description="Brief factual summary of the selected story")
    image_query: str = Field(description="Short search query for online images related to the selected story")
    source_titles: list[str] = Field(description="Titles of sources that support the selected story")
    rationale: str = Field(description="Why this story is the best single topic for a short news reel")
