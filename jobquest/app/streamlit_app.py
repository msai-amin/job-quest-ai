"""JobQuest AI Streamlit Application."""

import streamlit as st
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import JobQuest components
from ..core.schemas import ResumeProfile, JobPosting, Skills, Experience, Location, LocationType, SeniorityLevel, Salary
from ..core.rag.pipeline import RAGPipeline
from ..core.matching.scoring import JobMatcher
from ..core.ingest import PDFLoader, HTMLLoader, DOCXLoader, JobNormalizer

# Page configuration
st.set_page_config(
    page_title="JobQuest AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .job-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e9ecef;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .skill-tag {
        background-color: #e3f2fd;
        color: #1976d2;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
        margin: 0.125rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application."""
    st.markdown('<h1 class="main-header">🔍 JobQuest AI</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">RAG-powered job matching & career collateral generator</p>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None
    if 'resume_profile' not in st.session_state:
        st.session_state.resume_profile = None
    if 'job_postings' not in st.session_state:
        st.session_state.job_postings = []
    if 'match_results' not in st.session_state:
        st.session_state.match_results = []
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "📄 Resume Upload", "💼 Job Management", "🔍 Job Matching", "📝 Cover Letters", "🎯 Interview Prep", "📊 Analytics"]
    )
    
    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "📄 Resume Upload":
        show_resume_upload_page()
    elif page == "💼 Job Management":
        show_job_management_page()
    elif page == "🔍 Job Matching":
        show_job_matching_page()
    elif page == "📝 Cover Letters":
        show_cover_letters_page()
    elif page == "🎯 Interview Prep":
        show_interview_prep_page()
    elif page == "📊 Analytics":
        show_analytics_page()


def show_home_page():
    """Display the home page."""
    st.markdown('<h2 class="sub-header">Welcome to JobQuest AI</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **JobQuest AI** is your intelligent career companion that uses advanced AI to:
        
        🎯 **Match you with the perfect jobs** using RAG-powered analysis
        📝 **Generate personalized cover letters** based on job requirements
        🎯 **Prepare you for interviews** with targeted questions and answers
        📊 **Analyze skill gaps** and provide learning recommendations
        
        ### How it works:
        1. **Upload your resume** - We'll extract your skills and experience
        2. **Add job postings** - Import jobs you're interested in
        3. **Get AI-powered matches** - Our system analyzes compatibility
        4. **Generate career materials** - Create tailored cover letters and prep
        """)
        
        # Quick start section
        st.markdown("### 🚀 Quick Start")
        if st.button("Upload Resume", type="primary"):
            st.switch_page("📄 Resume Upload")
        
        if st.button("Add Job Postings"):
            st.switch_page("💼 Job Management")
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("AI Models", "3 Active")
        st.metric("RAG Pipeline", "Ready")
        st.metric("Index Status", "Empty")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # System status
        st.markdown("### 🔧 System Status")
        if st.session_state.rag_pipeline:
            st.success("✅ RAG Pipeline Active")
            st.success("✅ Models Loaded")
        else:
            st.warning("⚠️ RAG Pipeline Not Initialized")
            st.info("Upload documents to start")


def show_resume_upload_page():
    """Display the resume upload page."""
    st.markdown('<h2 class="sub-header">📄 Resume Upload & Profile Creation</h2>', unsafe_allow_html=True)
    
    # File upload section
    st.markdown("### Upload Resume")
    uploaded_file = st.file_uploader(
        "Choose a resume file",
        type=['pdf', 'docx', 'txt'],
        help="Supported formats: PDF, DOCX, TXT"
    )
    
    if uploaded_file is not None:
        st.success(f"File uploaded: {uploaded_file.name}")
        
        # Process the file
        if st.button("Process Resume", type="primary"):
            with st.spinner("Processing resume..."):
                try:
                    # Create sample resume profile (in real app, would process actual file)
                    resume_profile = create_sample_resume_profile()
                    st.session_state.resume_profile = resume_profile
                    st.success("Resume processed successfully!")
                    
                    # Display profile
                    display_resume_profile(resume_profile)
                    
                except Exception as e:
                    st.error(f"Error processing resume: {e}")
    
    # Manual profile creation
    st.markdown("### Or Create Profile Manually")
    if st.button("Create Manual Profile"):
        resume_profile = create_manual_profile()
        if resume_profile:
            st.session_state.resume_profile = resume_profile
            st.success("Profile created successfully!")
            display_resume_profile(resume_profile)


def show_job_management_page():
    """Display the job management page."""
    st.markdown('<h2 class="sub-header">💼 Job Posting Management</h2>', unsafe_allow_html=True)
    
    # Add new job
    st.markdown("### Add New Job Posting")
    
    with st.form("add_job_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            job_title = st.text_input("Job Title", placeholder="e.g., Senior Python Developer")
            company = st.text_input("Company", placeholder="e.g., TechCorp Inc.")
            location_type = st.selectbox("Location Type", ["remote", "hybrid", "onsite"])
            city = st.text_input("City (optional)")
            state = st.text_input("State (optional)")
            
        with col2:
            seniority = st.selectbox("Seniority Level", ["junior", "mid", "senior", "lead", "principal"])
            salary_min = st.number_input("Salary Min (USD)", min_value=0, value=80000)
            salary_max = st.number_input("Salary Max (USD)", min_value=0, value=120000)
            industry = st.text_input("Industry (optional)")
        
        job_description = st.text_area("Job Description", height=200, 
                                     placeholder="Paste the full job description here...")
        
        # Skills section
        st.markdown("### Required Skills")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            core_skills = st.text_area("Core Skills (one per line)", height=100,
                                     placeholder="Python\nJavaScript\nSQL")
        with col2:
            framework_skills = st.text_area("Framework Skills (one per line)", height=100,
                                          placeholder="Django\nReact\nNode.js")
        with col3:
            cloud_skills = st.text_area("Cloud Skills (one per line)", height=100,
                                      placeholder="AWS\nDocker\nKubernetes")
        
        if st.form_submit_button("Add Job Posting", type="primary"):
            if job_title and company and job_description:
                # Create job posting
                job = create_job_posting(
                    title=job_title,
                    company=company,
                    location_type=location_type,
                    city=city,
                    state=state,
                    seniority=seniority,
                    salary_min=salary_min,
                    salary_max=salary_max,
                    industry=industry,
                    description=job_description,
                    core_skills=core_skills.split('\n') if core_skills else [],
                    framework_skills=framework_skills.split('\n') if framework_skills else [],
                    cloud_skills=cloud_skills.split('\n') if cloud_skills else []
                )
                
                st.session_state.job_postings.append(job)
                st.success(f"Job posting added: {job.title} at {job.company}")
            else:
                st.error("Please fill in all required fields")
    
    # Display existing jobs
    if st.session_state.job_postings:
        st.markdown("### Existing Job Postings")
        for i, job in enumerate(st.session_state.job_postings):
            display_job_posting(job, i)


def show_job_matching_page():
    """Display the job matching page."""
    st.markdown('<h2 class="sub-header">🔍 Job Matching & Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.resume_profile:
        st.warning("Please upload a resume first!")
        if st.button("Go to Resume Upload"):
            st.switch_page("📄 Resume Upload")
        return
    
    if not st.session_state.job_postings:
        st.warning("Please add some job postings first!")
        if st.button("Go to Job Management"):
            st.switch_page("💼 Job Management")
        return
    
    # Initialize RAG pipeline if needed
    if not st.session_state.rag_pipeline:
        if st.button("Initialize AI Pipeline", type="primary"):
            with st.spinner("Initializing AI pipeline..."):
                try:
                    # Initialize RAG pipeline
                    st.session_state.rag_pipeline = RAGPipeline()
                    
                    # Add sample documents to index
                    add_sample_documents_to_index()
                    st.success("AI pipeline initialized successfully!")
                except Exception as e:
                    st.error(f"Failed to initialize pipeline: {e}")
                    return
    
    # Job matching
    st.markdown("### Run Job Matching")
    if st.button("Find Best Matches", type="primary"):
        with st.spinner("Analyzing job matches..."):
            try:
                # Run job matching
                job_matcher = JobMatcher()
                match_results = job_matcher.match_jobs(
                    st.session_state.resume_profile,
                    st.session_state.job_postings,
                    top_k=5
                )
                
                st.session_state.match_results = match_results
                st.success(f"Found {len(match_results)} top matches!")
                
            except Exception as e:
                st.error(f"Job matching failed: {e}")
    
    # Display results
    if st.session_state.match_results:
        st.markdown("### 🎯 Top Job Matches")
        
        for i, match in enumerate(st.session_state.match_results):
            with st.expander(f"#{i+1} - {match.job_id} (Score: {match.score:.3f})"):
                display_match_result(match)


def show_cover_letters_page():
    """Display the cover letters page."""
    st.markdown('<h2 class="sub-header">📝 Cover Letter Generation</h2>', unsafe_allow_html=True)
    
    if not st.session_state.resume_profile:
        st.warning("Please upload a resume first!")
        return
    
    if not st.session_state.job_postings:
        st.warning("Please add some job postings first!")
        return
    
    # Select job for cover letter
    st.markdown("### Select Job for Cover Letter")
    job_options = {f"{job.title} at {job.company}": job for job in st.session_state.job_postings}
    selected_job_key = st.selectbox("Choose a job:", list(job_options.keys()))
    
    if selected_job_key and st.button("Generate Cover Letter", type="primary"):
        selected_job = job_options[selected_job_key]
        
        with st.spinner("Generating cover letter..."):
            try:
                if st.session_state.rag_pipeline:
                    # Generate cover letter using RAG pipeline
                    result = st.session_state.rag_pipeline.generate_cover_letter(
                        st.session_state.resume_profile, selected_job
                    )
                    
                    if 'error' not in result:
                        st.markdown("### Generated Cover Letter")
                        st.markdown("**Note:** This is a prompt structure. In a full implementation, this would call an LLM to generate the actual cover letter.")
                        
                        st.json(result)
                    else:
                        st.error(result['error'])
                else:
                    st.error("AI pipeline not initialized. Please run job matching first.")
                    
            except Exception as e:
                st.error(f"Cover letter generation failed: {e}")


def show_interview_prep_page():
    """Display the interview preparation page."""
    st.markdown('<h2 class="sub-header">🎯 Interview Preparation</h2>', unsafe_allow_html=True)
    
    if not st.session_state.resume_profile:
        st.warning("Please upload a resume first!")
        return
    
    if not st.session_state.job_postings:
        st.warning("Please add some job postings first!")
        return
    
    # Select job for interview prep
    st.markdown("### Select Job for Interview Prep")
    job_options = {f"{job.title} at {job.company}": job for job in st.session_state.job_postings}
    selected_job_key = st.selectbox("Choose a job:", list(job_options.keys()))
    
    if selected_job_key and st.button("Generate Interview Prep", type="primary"):
        selected_job = job_options[selected_job_key]
        
        with st.spinner("Generating interview preparation materials..."):
            try:
                if st.session_state.rag_pipeline:
                    # Generate interview prep using RAG pipeline
                    result = st.session_state.rag_pipeline.generate_interview_prep(
                        st.session_state.resume_profile, selected_job
                    )
                    
                    if 'error' not in result:
                        st.markdown("### Generated Interview Preparation")
                        st.markdown("**Note:** This is a prompt structure. In a full implementation, this would call an LLM to generate the actual content.")
                        
                        st.json(result)
                    else:
                        st.error(result['error'])
                else:
                    st.error("AI pipeline not initialized. Please run job matching first.")
                    
            except Exception as e:
                st.error(f"Interview prep generation failed: {e}")


def show_analytics_page():
    """Display the analytics page."""
    st.markdown('<h2 class="sub-header">📊 Analytics & Insights</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Profile Statistics")
        if st.session_state.resume_profile:
            profile = st.session_state.resume_profile
            
            st.metric("Total Skills", len(profile.skills.core) + len(profile.skills.frameworks) + 
                     len(profile.skills.cloud) + len(profile.skills.tools))
            st.metric("Experience Entries", len(profile.experience))
            st.metric("Core Skills", len(profile.skills.core))
            st.metric("Framework Skills", len(profile.skills.frameworks))
        else:
            st.info("No resume profile uploaded")
    
    with col2:
        st.markdown("### Job Postings")
        st.metric("Total Jobs", len(st.session_state.job_postings))
        st.metric("Match Results", len(st.session_state.match_results))
        
        if st.session_state.job_postings:
            # Job type distribution
            location_types = {}
            seniority_levels = {}
            
            for job in st.session_state.job_postings:
                location_types[job.location.type.value] = location_types.get(job.location.type.value, 0) + 1
                seniority_levels[job.seniority.value] = seniority_levels.get(job.seniority.value, 0) + 1
            
            st.markdown("**Location Types:**")
            for loc_type, count in location_types.items():
                st.write(f"- {loc_type.title()}: {count}")
            
            st.markdown("**Seniority Levels:**")
            for level, count in seniority_levels.items():
                st.write(f"- {level.title()}: {count}")
    
    # RAG Pipeline Stats
    if st.session_state.rag_pipeline:
        st.markdown("### AI Pipeline Statistics")
        try:
            stats = st.session_state.rag_pipeline.get_pipeline_stats()
            st.json(stats)
        except Exception as e:
            st.error(f"Failed to get pipeline stats: {e}")


# Helper functions
def create_sample_resume_profile() -> ResumeProfile:
    """Create a sample resume profile for demonstration."""
    skills = Skills(
        core=["Python", "JavaScript", "SQL", "Git"],
        frameworks=["Django", "React", "Node.js", "Express"],
        cloud=["AWS", "Docker", "Kubernetes"],
        tools=["VS Code", "Postman", "Jira"],
        soft_skills=["Team Leadership", "Problem Solving", "Communication"]
    )
    
    experience = [
        Experience(
            title="Senior Software Engineer",
            organization="TechCorp Inc.",
            start_date=datetime.now(),
            current=True,
            description="Led development of microservices architecture using Python and Django",
            skills=["Python", "Django", "AWS", "Docker"],
            achievements=["Reduced API response time by 40%", "Mentored 3 junior developers"]
        ),
        Experience(
            title="Software Developer",
            organization="StartupXYZ",
            start_date=datetime.now(),
            end_date=datetime.now(),
            current=False,
            description="Built full-stack web applications using React and Node.js",
            skills=["JavaScript", "React", "Node.js", "MongoDB"],
            achievements=["Developed 5 client projects", "Improved code quality score to 95%"]
        )
    ]
    
    return ResumeProfile(
        id="sample_profile_001",
        summary="Experienced software engineer with 5+ years building scalable web applications. Expert in Python, Django, and modern web technologies. Passionate about clean code and team collaboration.",
        skills=skills,
        experience=experience,
        location_preferences=["San Francisco", "New York", "Remote"],
        salary_target=Salary(min=100000, max=150000),
        remote_preference=LocationType.REMOTE,
        industries=["Technology", "Fintech", "Healthcare"]
    )


def create_manual_profile() -> Optional[ResumeProfile]:
    """Create a resume profile through manual input."""
    st.markdown("### Manual Profile Creation")
    
    with st.form("manual_profile_form"):
        summary = st.text_area("Professional Summary", height=100)
        
        col1, col2 = st.columns(2)
        with col1:
            core_skills = st.text_area("Core Skills (one per line)")
            framework_skills = st.text_area("Framework Skills (one per line)")
        with col2:
            cloud_skills = st.text_area("Cloud Skills (one per line)")
            tool_skills = st.text_area("Tool Skills (one per line)")
        
        location_prefs = st.text_input("Preferred Locations (comma-separated)")
        salary_min = st.number_input("Salary Target Min", min_value=0, value=80000)
        salary_max = st.number_input("Salary Target Max", min_value=0, value=120000)
        
        if st.form_submit_button("Create Profile"):
            if summary:
                skills = Skills(
                    core=core_skills.split('\n') if core_skills else [],
                    frameworks=framework_skills.split('\n') if framework_skills else [],
                    cloud=cloud_skills.split('\n') if cloud_skills else [],
                    tools=tool_skills.split('\n') if tool_skills else []
                )
                
                profile = ResumeProfile(
                    id=f"manual_profile_{len(st.session_state.job_postings) + 1}",
                    summary=summary,
                    skills=skills,
                    location_preferences=[loc.strip() for loc in location_prefs.split(',') if loc.strip()],
                    salary_target=Salary(min=salary_min, max=salary_max)
                )
                
                return profile
    
    return None


def create_job_posting(title: str, company: str, location_type: str, city: str, state: str,
                      seniority: str, salary_min: int, salary_max: int, industry: str,
                      description: str, core_skills: List[str], framework_skills: List[str],
                      cloud_skills: List[str]) -> JobPosting:
    """Create a job posting from form data."""
    location = Location(
        type=LocationType(location_type),
        city=city if city else None,
        state=state if state else None,
        country="US"
    )
    
    salary = Salary(min=salary_min, max=salary_max)
    
    skills = Skills(
        core=core_skills,
        frameworks=framework_skills,
        cloud=cloud_skills,
        tools=[],
        soft_skills=[]
    )
    
    # Extract requirements from description (simple approach)
    requirements = [line.strip() for line in description.split('\n') if line.strip() and len(line.strip()) > 20]
    
    return JobPosting(
        id=f"job_{len(st.session_state.job_postings) + 1}",
        title=title,
        company=company,
        location=location,
        posted_at=datetime.now(),
        salary=salary,
        requirements=requirements[:10],  # Limit to top 10
        description=description,
        skills=skills,
        seniority=SeniorityLevel(seniority),
        industry=industry if industry else None
    )


def display_resume_profile(profile: ResumeProfile):
    """Display a resume profile."""
    st.markdown("### 📋 Resume Profile")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"**Summary:** {profile.summary}")
        
        if profile.experience:
            st.markdown("**Experience:**")
            for exp in profile.experience:
                st.markdown(f"- **{exp.title}** at {exp.organization}")
                st.markdown(f"  {exp.description}")
    
    with col2:
        st.markdown("**Skills:**")
        for skill in profile.skills.core:
            st.markdown(f'<span class="skill-tag">{skill}</span>', unsafe_allow_html=True)
        
        st.markdown("**Location Preferences:**")
        for loc in profile.location_preferences:
            st.write(f"- {loc}")
        
        if profile.salary_target:
            st.markdown(f"**Salary Target:** ${profile.salary_target.min:,} - ${profile.salary_target.max:,}")


def display_job_posting(job: JobPosting, index: int):
    """Display a job posting."""
    with st.expander(f"{job.title} at {job.company}"):
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"**Company:** {job.company}")
            st.markdown(f"**Location:** {job.location.type.value.title()}")
            if job.location.city:
                st.markdown(f"**City:** {job.location.city}, {job.location.state}")
            st.markdown(f"**Seniority:** {job.seniority.value.title()}")
            st.markdown(f"**Industry:** {job.industry or 'Not specified'}")
            
            if job.salary:
                st.markdown(f"**Salary:** ${job.salary.min:,} - ${job.salary.max:,}")
        
        with col2:
            st.markdown("**Required Skills:**")
            for skill in job.skills.core[:5]:  # Show top 5
                st.markdown(f'<span class="skill-tag">{skill}</span>', unsafe_allow_html=True)
        
        # Actions
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button(f"Generate Cover Letter", key=f"cover_{index}"):
                st.switch_page("📝 Cover Letters")
        with col2:
            if st.button(f"Interview Prep", key=f"prep_{index}"):
                st.switch_page("🎯 Interview Prep")
        with col3:
            if st.button(f"Delete", key=f"delete_{index}"):
                st.session_state.job_postings.pop(index)
                st.rerun()


def display_match_result(match: 'MatchResult'):
    """Display a job match result."""
    st.markdown(f"**Match Score:** {match.score:.3f}")
    st.markdown(f"**Location Fit:** {match.location_fit:.3f}")
    st.markdown(f"**Salary Fit:** {match.salary_fit:.3f}")
    st.markdown(f"**Seniority Fit:** {match.seniority_fit:.3f}")
    
    st.markdown("**Fit Reasons:**")
    for reason in match.fit_reasons:
        st.write(f"- {reason}")
    
    if match.skill_gaps:
        st.markdown("**Skill Gaps:**")
        for gap in match.skill_gaps:
            st.write(f"- {gap}")


def add_sample_documents_to_index():
    """Add sample documents to the RAG index for demonstration."""
    try:
        # Create sample snippets
        from ..core.schemas import Snippet
        
        sample_snippets = [
            Snippet(
                id="sample_1",
                text="Python developer with Django experience required. Must have 3+ years building web applications.",
                source_id="sample_job_1",
                source_type="job_posting"
            ),
            Snippet(
                id="sample_2",
                text="React and Node.js experience preferred. Knowledge of cloud platforms like AWS is a plus.",
                source_id="sample_job_1",
                source_type="job_posting"
            ),
            Snippet(
                id="sample_3",
                text="Senior software engineer role focusing on backend development and system architecture.",
                source_id="sample_job_1",
                source_type="job_posting"
            )
        ]
        
        # Add to index
        st.session_state.rag_pipeline.add_documents(sample_snippets)
        
    except Exception as e:
        logger.error(f"Failed to add sample documents: {e}")


if __name__ == "__main__":
    main()
