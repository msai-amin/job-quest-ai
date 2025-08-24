#!/usr/bin/env python3
"""Script to build RAG index from sample data."""

import json
import logging
from pathlib import Path
import sys

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from jobquest.core.schemas import Snippet, JobPosting
from jobquest.core.rag.pipeline import RAGPipeline
from jobquest.core.ingest.job_normalizer import JobNormalizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_sample_jobs() -> list[JobPosting]:
    """Load sample job postings from JSON file."""
    sample_file = Path(__file__).parent.parent / "data" / "samples" / "sample_jobs.json"
    
    if not sample_file.exists():
        logger.error(f"Sample jobs file not found: {sample_file}")
        return []
    
    try:
        with open(sample_file, 'r') as f:
            jobs_data = json.load(f)
        
        # Convert to JobPosting objects
        jobs = []
        for job_data in jobs_data:
            try:
                # Parse the posted_at string to datetime
                from datetime import datetime
                if isinstance(job_data['posted_at'], str):
                    job_data['posted_at'] = datetime.fromisoformat(job_data['posted_at'].replace('Z', '+00:00'))
                
                job = JobPosting(**job_data)
                jobs.append(job)
            except Exception as e:
                logger.warning(f"Failed to parse job {job_data.get('id', 'unknown')}: {e}")
                continue
        
        logger.info(f"Loaded {len(jobs)} sample jobs")
        return jobs
        
    except Exception as e:
        logger.error(f"Failed to load sample jobs: {e}")
        return []


def create_snippets_from_jobs(jobs: list[JobPosting]) -> list[Snippet]:
    """Create text snippets from job postings."""
    snippets = []
    
    for job in jobs:
        # Create snippets from different parts of the job
        job_texts = [
            f"Job Title: {job.title}",
            f"Company: {job.company}",
            f"Description: {job.description}",
            f"Requirements: {'; '.join(job.requirements)}",
            f"Nice to have: {'; '.join(job.nice_to_have)}",
            f"Core Skills: {', '.join(job.skills.core)}",
            f"Framework Skills: {', '.join(job.skills.frameworks)}",
            f"Cloud Skills: {', '.join(job.skills.cloud)}",
            f"Tool Skills: {', '.join(job.skills.tools)}"
        ]
        
        for i, text in enumerate(job_texts):
            if text.strip():
                snippet = Snippet(
                    id=f"{job.id}_snippet_{i}",
                    text=text.strip(),
                    source_id=job.id,
                    source_type="job_posting",
                    metadata={
                        "job_title": job.title,
                        "company": job.company,
                        "seniority": job.seniority.value,
                        "location_type": job.location.type.value
                    }
                )
                snippets.append(snippet)
    
    logger.info(f"Created {len(snippets)} snippets from {len(jobs)} jobs")
    return snippets


def build_index():
    """Build the RAG index from sample data."""
    logger.info("Starting index build process...")
    
    # Load sample jobs
    jobs = load_sample_jobs()
    if not jobs:
        logger.error("No jobs loaded, cannot build index")
        return False
    
    # Create snippets
    snippets = create_snippets_from_jobs(jobs)
    if not snippets:
        logger.error("No snippets created, cannot build index")
        return False
    
    try:
        # Initialize RAG pipeline
        logger.info("Initializing RAG pipeline...")
        pipeline = RAGPipeline()
        
        # Add documents to index
        logger.info("Adding documents to index...")
        pipeline.add_documents(snippets)
        
        # Save index
        index_path = Path(__file__).parent.parent / "data" / "index" / "jobquest_index"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving index to {index_path}")
        pipeline.save_index(index_path)
        
        # Get pipeline stats
        stats = pipeline.get_pipeline_stats()
        logger.info("Index build completed successfully!")
        logger.info(f"Pipeline stats: {json.dumps(stats, indent=2)}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to build index: {e}")
        return False


def main():
    """Main function."""
    logger.info("JobQuest AI - Index Builder")
    logger.info("=" * 40)
    
    success = build_index()
    
    if success:
        logger.info("✅ Index built successfully!")
        logger.info("You can now run the Streamlit app to use the indexed data.")
    else:
        logger.error("❌ Index build failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
