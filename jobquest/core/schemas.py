"""Core data schemas for JobQuest AI."""

from datetime import datetime
from typing import List, Optional, Union
from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


class LocationType(str, Enum):
    """Types of job locations."""
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class SeniorityLevel(str, Enum):
    """Job seniority levels."""
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    PRINCIPAL = "principal"


class Location(BaseModel):
    """Job location information."""
    type: LocationType
    city: Optional[str] = None
    state: Optional[str] = None
    country: Optional[str] = None
    timezone: Optional[str] = None


class Salary(BaseModel):
    """Salary information."""
    min: Optional[float] = None
    max: Optional[float] = None
    currency: str = "USD"
    period: str = "yearly"  # yearly, monthly, hourly


class Skills(BaseModel):
    """Skills categorization."""
    core: List[str] = Field(default_factory=list, description="Core technical skills")
    frameworks: List[str] = Field(default_factory=list, description="Framework/library skills")
    cloud: List[str] = Field(default_factory=list, description="Cloud platform skills")
    tools: List[str] = Field(default_factory=list, description="Development tools")
    soft_skills: List[str] = Field(default_factory=list, description="Soft skills")


class Experience(BaseModel):
    """Work experience entry."""
    title: str
    organization: str
    start_date: datetime
    end_date: Optional[datetime] = None
    current: bool = False
    description: str
    skills: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)


class JobPosting(BaseModel):
    """Job posting data structure."""
    id: str = Field(..., description="Unique job identifier")
    title: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    location: Location
    posted_at: datetime
    salary: Optional[Salary] = None
    requirements: List[str] = Field(default_factory=list, description="Required skills/experience")
    nice_to_have: List[str] = Field(default_factory=list, description="Preferred skills/experience")
    description: str = Field(..., description="Full job description")
    skills: Skills = Field(default_factory=Skills)
    seniority: SeniorityLevel
    source_url: Optional[HttpUrl] = None
    industry: Optional[str] = None
    employment_type: Optional[str] = None  # full-time, part-time, contract, etc.
    
    class Config:
        """Pydantic configuration."""
        use_enum_values = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ResumeProfile(BaseModel):
    """User resume/profile data structure."""
    id: str = Field(..., description="Unique profile identifier")
    summary: str = Field(..., description="Professional summary")
    skills: Skills
    experience: List[Experience] = Field(default_factory=list)
    education: List[dict] = Field(default_factory=list)
    location_preferences: List[str] = Field(default_factory=list, description="Preferred locations")
    salary_target: Optional[Salary] = None
    remote_preference: Optional[LocationType] = None
    industries: List[str] = Field(default_factory=list, description="Preferred industries")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        """Pydantic configuration."""
        use_enum_values = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Snippet(BaseModel):
    """Text snippet with metadata."""
    id: str = Field(..., description="Unique snippet identifier")
    text: str = Field(..., description="Snippet text content")
    source_id: str = Field(..., description="Source document ID")
    source_type: str = Field(..., description="Source type (job, resume, etc.)")
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    metadata: dict = Field(default_factory=dict)


class MatchResult(BaseModel):
    """Job matching result."""
    job_id: str = Field(..., description="Matched job ID")
    score: float = Field(..., ge=0.0, le=1.0, description="Match score 0-1")
    fit_reasons: List[str] = Field(default_factory=list, description="Why this job fits")
    skill_gaps: List[str] = Field(default_factory=list, description="Missing skills")
    relevant_snippets: List[str] = Field(default_factory=list, description="Relevant snippet IDs")
    location_fit: float = Field(..., ge=0.0, le=1.0, description="Location compatibility")
    salary_fit: float = Field(..., ge=0.0, le=1.0, description="Salary compatibility")
    seniority_fit: float = Field(..., ge=0.0, le=1.0, description="Seniority compatibility")


class CoverLetter(BaseModel):
    """Generated cover letter."""
    job_id: str = Field(..., description="Target job ID")
    content: str = Field(..., description="Cover letter content")
    word_count: int = Field(..., description="Word count")
    cited_snippets: List[str] = Field(default_factory=list, description="Cited snippet IDs")
    tone: str = Field(..., description="Writing tone used")
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class InterviewPrep(BaseModel):
    """Interview preparation materials."""
    job_id: str = Field(..., description="Target job ID")
    questions: List[dict] = Field(..., description="Likely interview questions")
    answer_scaffolds: List[dict] = Field(..., description="Answer frameworks")
    key_points: List[str] = Field(default_factory=list, description="Key talking points")
    cited_snippets: List[str] = Field(default_factory=list, description="Cited snippet IDs")
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class SkillGapAnalysis(BaseModel):
    """Skill gap analysis."""
    job_id: str = Field(..., description="Target job ID")
    missing_skills: List[str] = Field(..., description="Skills user lacks")
    learning_path: List[dict] = Field(..., description="Learning recommendations")
    priority_order: List[str] = Field(..., description="Skills in priority order")
    estimated_time: str = Field(..., description="Estimated time to acquire skills")
    cited_snippets: List[str] = Field(default_factory=list, description="Cited snippet IDs")
    generated_at: datetime = Field(default_factory=datetime.utcnow)
