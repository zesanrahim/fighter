from pydantic import BaseModel, Field   



class NormalizedLandmark(BaseModel):
    x: float = Field(
        ...,
        description="The x coordinate of the landmark, normalized to [0.0, 1.0] by the image width",
    )
    y: float = Field(
        ...,
        description="The y coordinate of the landmark, normalized to [0.0, 1.0] by the image height",
    )
    z: float = Field(
        ...,
        description="The z coordinate of the landmark, normalized to roughly the same scale as x",
    )
    visibility: float = Field(
        ...,
        description="The visibility of the landmark. The value is in [0.0, 1.0], "
                    "where 0.0 means not visible and 1.0 means fully visible.",
    )

class PoseLandmarks(BaseModel):
    
    video_id: str
    frame_index: int
    timestamp_ms: int
    fps: float
    person_detected: int = Field(
        default=1,
        description="Number of persons detected in the frame",
        )
    normalized_landmarks: list[NormalizedLandmark] = Field(
        default_factory=list,
        description="List of normalized landmarks for each detected person",
        )
    
    