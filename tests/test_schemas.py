"""Tests for core schemas."""

import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from jobquest.core.schemas import (
    JobPosting, ResumeProfile, Skills, Experience, Location, 
    LocationType, SeniorityLevel, Salary, Snippet
)


class TestLocation:
    """Test Location schema."""
    
    def test_location_creation(self):
        """Test creating a location with valid data."""
        location = Location(
            type=LocationType.REMOTE,
            city="San Francisco",
            state="CA",
            country="US"
        )
        
        assert location.type == LocationType.REMOTE
        assert location.city == "San Francisco"
        assert location.state == "CA"
        assert location.country == "US"
    
    def test_location_minimal(self):
        """Test creating a location with minimal data."""
        location = Location(type=LocationType.ONSITE)
        
        assert location.type == LocationType.ONSITE
        assert location.city is None
        assert location.state is None
        assert location.country is None


class TestSalary:
    """Test Salary schema."""
    
    def test_salary_creation(self):
        """Test creating a salary with valid data."""
        salary = Salary(
            min=80000,
            max=120000,
            currency="USD",
            period="yearly"
        )
        
        assert salary.min == 80000
        assert salary.max == 120000
        assert salary.currency == "USD"
        assert salary.period == "yearly"
    
    def test_salary_defaults(self):
        """Test salary with default values."""
        salary = Salary(min=100000)
        
        assert salary.min == 100000
        assert salary.max is None
        assert salary.currency == "USD"
        assert salary.period == "yearly"


class TestSkills:
    """Test Skills schema."""
    
    def test_skills_creation(self):
        """Test creating skills with valid data."""
        skills = Skills(
            core=["Python", "JavaScript"],
            frameworks=["Django", "React"],
            cloud=["AWS", "Docker"],
            tools=["Git", "VS Code"],
            soft_skills=["Communication", "Leadership"]
        )
        
        assert len(skills.core) == 2
        assert "Python" in skills.core
        assert len(skills.frameworks) == 2
        assert "Django" in skills.frameworks
    
    def test_skills_empty(self):
        """Test creating skills with empty lists."""
        skills = Skills()
        
        assert skills.core == []
        assert skills.frameworks == []
        assert skills.cloud == []
        assert skills.tools == []
        assert skills.soft_skills == []


class TestExperience:
    """Test Experience schema."""
    
    def test_experience_creation(self):
        """Test creating experience with valid data."""
        start_date = datetime.now(timezone.utc)
        experience = Experience(
            title="Software Engineer",
            organization="TechCorp",
            start_date=start_date,
            current=True,
            description="Built web applications",
            skills=["Python", "Django"],
            achievements=["Improved performance by 50%"]
        )
        
        assert experience.title == "Software Engineer"
        assert experience.organization == "TechCorp"
        assert experience.start_date == start_date
        assert experience.current is True
        assert experience.end_date is None
        assert len(experience.skills) == 2
        assert len(experience.achievements) == 1


class TestJobPosting:
    """Test JobPosting schema."""
    
    def test_job_posting_creation(self):
        """Test creating a job posting with valid data."""
        location = Location(type=LocationType.HYBRID)
        salary = Salary(min=100000, max=150000)
        skills = Skills(core=["Python", "JavaScript"])
        
        job = JobPosting(
            id="job_001",
            title="Senior Developer",
            company="TechCorp",
            location=location,
            posted_at=datetime.now(timezone.utc),
            salary=salary,
            requirements=["5+ years experience"],
            description="Great job opportunity",
            skills=skills,
            seniority=SeniorityLevel.SENIOR
        )
        
        assert job.id == "job_001"
        assert job.title == "Senior Developer"
        assert job.company == "TechCorp"
        assert job.location.type == LocationType.HYBRID
        assert job.salary.min == 100000
        assert job.seniority == SeniorityLevel.SENIOR
    
    def test_job_posting_required_fields(self):
        """Test that required fields are enforced."""
        with pytest.raises(ValidationError):
            JobPosting(
                id="job_001",
                title="",  # Empty title should fail
                company="TechCorp",
                location=Location(type=LocationType.ONSITE),
                posted_at=datetime.now(timezone.utc),
                description="Job description",
                skills=Skills(),
                seniority=SeniorityLevel.MID
            )


class TestResumeProfile:
    """Test ResumeProfile schema."""
    
    def test_resume_profile_creation(self):
        """Test creating a resume profile with valid data."""
        skills = Skills(core=["Python", "SQL"])
        experience = [
            Experience(
                title="Developer",
                organization="Startup",
                start_date=datetime.now(timezone.utc),
                current=True,
                description="Built applications",
                skills=["Python"],
                achievements=[]
            )
        ]
        
        profile = ResumeProfile(
            id="profile_001",
            summary="Experienced developer",
            skills=skills,
            experience=experience,
            location_preferences=["San Francisco", "Remote"],
            salary_target=Salary(min=80000, max=120000),
            remote_preference=LocationType.REMOTE,
            industries=["Technology"]
        )
        
        assert profile.id == "profile_001"
        assert profile.summary == "Experienced developer"
        assert len(profile.skills.core) == 2
        assert len(profile.experience) == 1
        assert len(profile.location_preferences) == 2
        assert profile.remote_preference == LocationType.REMOTE
    
    def test_resume_profile_defaults(self):
        """Test resume profile with default values."""
        profile = ResumeProfile(
            id="profile_002",
            summary="Developer profile",
            skills=Skills()
        )
        
        assert profile.experience == []
        assert profile.location_preferences == []
        assert profile.salary_target is None
        assert profile.remote_preference is None
        assert profile.industries == []


class TestSnippet:
    """Test Snippet schema."""
    
    def test_snippet_creation(self):
        """Test creating a snippet with valid data."""
        snippet = Snippet(
            id="snippet_001",
            text="This is a sample text snippet",
            source_id="doc_001",
            source_type="job_posting",
            start_char=0,
            end_char=35,
            metadata={"page": 1}
        )
        
        assert snippet.id == "snippet_001"
        assert snippet.text == "This is a sample text snippet"
        assert snippet.source_id == "doc_001"
        assert snippet.source_type == "job_posting"
        assert snippet.start_char == 0
        assert snippet.end_char == 35
        assert snippet.metadata["page"] == 1
    
    def test_snippet_minimal(self):
        """Test creating a snippet with minimal data."""
        snippet = Snippet(
            id="snippet_002",
            text="Minimal snippet",
            source_id="doc_002",
            source_type="resume"
        )
        
        assert snippet.start_char is None
        assert snippet.end_char is None
        assert snippet.metadata == {}


class TestEnums:
    """Test enum values."""
    
    def test_location_types(self):
        """Test location type enum values."""
        assert LocationType.REMOTE.value == "remote"
        assert LocationType.HYBRID.value == "hybrid"
        assert LocationType.ONSITE.value == "onsite"
    
    def test_seniority_levels(self):
        """Test seniority level enum values."""
        assert SeniorityLevel.JUNIOR.value == "junior"
        assert SeniorityLevel.MID.value == "mid"
        assert SeniorityLevel.SENIOR.value == "senior"
        assert SeniorityLevel.LEAD.value == "lead"
        assert SeniorityLevel.PRINCIPAL.value == "principal"
