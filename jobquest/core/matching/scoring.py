"""Job matching and scoring system."""

import logging
from typing import List, Dict, Any, Tuple
from datetime import datetime, timezone
import numpy as np

from ..schemas import JobPosting, ResumeProfile, MatchResult, Skills
from .skills import SkillsAnalyzer

logger = logging.getLogger(__name__)


class JobMatcher:
    """Job matching and scoring system."""
    
    def __init__(self):
        """Initialize the job matcher."""
        self.skills_analyzer = SkillsAnalyzer()
        
        # Scoring weights
        self.weights = {
            'cosine_similarity': 0.45,
            'skill_coverage': 0.25,
            'recency_boost': 0.15,
            'location_fit': 0.10,
            'salary_fit': 0.05
        }
    
    def match_jobs(self, resume: ResumeProfile, jobs: List[JobPosting], 
                   top_k: int = 10) -> List[MatchResult]:
        """Match resume to jobs and return ranked results.
        
        Args:
            resume: User resume/profile
            jobs: List of job postings to match against
            top_k: Number of top matches to return
            
        Returns:
            List of ranked match results
        """
        try:
            if not jobs:
                logger.warning("No jobs provided for matching")
                return []
            
            logger.info(f"Matching resume to {len(jobs)} jobs")
            
            # Calculate match scores for all jobs
            match_results = []
            for job in jobs:
                match_result = self._calculate_match_score(resume, job)
                match_results.append(match_result)
            
            # Sort by score (descending)
            match_results.sort(key=lambda x: x.score, reverse=True)
            
            # Return top k results
            top_results = match_results[:top_k]
            
            logger.info(f"Generated {len(top_results)} top matches")
            return top_results
            
        except Exception as e:
            logger.error(f"Job matching failed: {e}")
            raise Exception(f"Job matching failed: {e}")
    
    def _calculate_match_score(self, resume: ResumeProfile, job: JobPosting) -> MatchResult:
        """Calculate comprehensive match score for a single job.
        
        Args:
            resume: User resume/profile
            job: Job posting to match
            
        Returns:
            MatchResult with detailed scoring
        """
        try:
            # Calculate individual component scores
            cosine_score = self._calculate_cosine_similarity(resume, job)
            skill_score = self._calculate_skill_coverage(resume, job)
            recency_score = self._calculate_recency_boost(job)
            location_score = self._calculate_location_fit(resume, job)
            salary_score = self._calculate_salary_fit(resume, job)
            
            # Calculate weighted composite score
            composite_score = (
                self.weights['cosine_similarity'] * cosine_score +
                self.weights['skill_coverage'] * skill_score +
                self.weights['recency_boost'] * recency_score +
                self.weights['location_fit'] * location_score +
                self.weights['salary_fit'] * salary_score
            )
            
            # Generate fit reasons and skill gaps
            fit_reasons = self._generate_fit_reasons(resume, job, cosine_score, skill_score)
            skill_gaps = self._identify_skill_gaps(resume, job)
            
            # Create match result
            match_result = MatchResult(
                job_id=job.id,
                score=composite_score,
                fit_reasons=fit_reasons,
                skill_gaps=skill_gaps,
                relevant_snippets=[],  # Will be populated by RAG pipeline
                location_fit=location_score,
                salary_fit=salary_score,
                seniority_fit=self._calculate_seniority_fit(resume, job)
            )
            
            return match_result
            
        except Exception as e:
            logger.error(f"Score calculation failed for job {job.id}: {e}")
            # Return minimal match result on error
            return MatchResult(
                job_id=job.id,
                score=0.0,
                fit_reasons=["Error in score calculation"],
                skill_gaps=[],
                relevant_snippets=[],
                location_fit=0.0,
                salary_fit=0.0,
                seniority_fit=0.0
            )
    
    def _calculate_cosine_similarity(self, resume: ResumeProfile, job: JobPosting) -> float:
        """Calculate cosine similarity between resume and job.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Extract text content for comparison
            resume_text = self._extract_resume_text(resume)
            job_text = self._extract_job_text(job)
            
            # Simple text similarity (could be enhanced with embeddings)
            similarity = self._calculate_text_similarity(resume_text, job_text)
            
            return similarity
            
        except Exception as e:
            logger.warning(f"Cosine similarity calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _calculate_skill_coverage(self, resume: ResumeProfile, job: JobPosting) -> float:
        """Calculate skill coverage score.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Skill coverage score between 0 and 1
        """
        try:
            # Analyze skills using SkillsAnalyzer
            coverage_analysis = self.skills_analyzer.analyze_coverage(resume.skills, job.skills)
            
            return coverage_analysis['overall_coverage']
            
        except Exception as e:
            logger.warning(f"Skill coverage calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _calculate_recency_boost(self, job: JobPosting) -> float:
        """Calculate recency boost score.
        
        Args:
            job: Job posting
            
        Returns:
            Recency score between 0 and 1
        """
        try:
            if not job.posted_at:
                return 0.5  # Default neutral score
            
            # Calculate days since posting
            now = datetime.now(timezone.utc)
            days_since_posting = (now - job.posted_at).days
            
            # Boost for recent postings (last 7 days)
            if days_since_posting <= 7:
                return 1.0
            elif days_since_posting <= 30:
                return 0.8
            elif days_since_posting <= 90:
                return 0.6
            else:
                return 0.4
                
        except Exception as e:
            logger.warning(f"Recency boost calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _calculate_location_fit(self, resume: ResumeProfile, job: JobPosting) -> float:
        """Calculate location compatibility score.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Location fit score between 0 and 1
        """
        try:
            # Check remote preference compatibility
            if job.location.type.value == "remote":
                if resume.remote_preference and resume.remote_preference.value == "remote":
                    return 1.0
                elif resume.remote_preference and resume.remote_preference.value == "hybrid":
                    return 0.8
                else:
                    return 0.6  # Onsite preference but remote job
            
            elif job.location.type.value == "hybrid":
                if resume.remote_preference and resume.remote_preference.value == "hybrid":
                    return 1.0
                elif resume.remote_preference and resume.remote_preference.value == "remote":
                    return 0.8
                else:
                    return 0.7  # Onsite preference but hybrid job
            
            else:  # Onsite
                if resume.remote_preference and resume.remote_preference.value == "onsite":
                    return 1.0
                elif resume.remote_preference and resume.remote_preference.value == "hybrid":
                    return 0.8
                else:
                    return 0.5  # Remote preference but onsite job
                    
        except Exception as e:
            logger.warning(f"Location fit calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _calculate_salary_fit(self, resume: ResumeProfile, job: JobPosting) -> float:
        """Calculate salary compatibility score.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Salary fit score between 0 and 1
        """
        try:
            if not resume.salary_target or not job.salary:
                return 0.5  # Default neutral score if salary info missing
            
            # Extract salary ranges
            resume_min = resume.salary_target.min or 0
            resume_max = resume.salary_target.max or float('inf')
            job_min = job.salary.min or 0
            job_max = job.salary.max or float('inf')
            
            # Calculate overlap
            if resume_max < job_min:
                # Resume salary too low
                return 0.3
            elif resume_min > job_max:
                # Resume salary too high
                return 0.4
            else:
                # Salary ranges overlap
                overlap_min = max(resume_min, job_min)
                overlap_max = min(resume_max, job_max)
                overlap_ratio = (overlap_max - overlap_min) / max(resume_max - resume_min, 1)
                
                return 0.6 + (0.4 * overlap_ratio)
                
        except Exception as e:
            logger.warning(f"Salary fit calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _calculate_seniority_fit(self, resume: ResumeProfile, job: JobPosting) -> float:
        """Calculate seniority level compatibility.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Seniority fit score between 0 and 1
        """
        try:
            # Simple seniority mapping (could be enhanced)
            seniority_levels = {
                'junior': 1,
                'mid': 2,
                'senior': 3,
                'lead': 4,
                'principal': 5
            }
            
            # Get seniority levels
            job_level = seniority_levels.get(job.seniority.value, 3)
            
            # Estimate resume seniority from experience
            experience_years = self._estimate_experience_years(resume)
            
            if experience_years <= 2:
                resume_level = 1  # Junior
            elif experience_years <= 5:
                resume_level = 2  # Mid
            elif experience_years <= 8:
                resume_level = 3  # Senior
            elif experience_years <= 12:
                resume_level = 4  # Lead
            else:
                resume_level = 5  # Principal
            
            # Calculate fit (closer levels = higher score)
            level_diff = abs(job_level - resume_level)
            if level_diff == 0:
                return 1.0
            elif level_diff == 1:
                return 0.8
            elif level_diff == 2:
                return 0.6
            else:
                return 0.4
                
        except Exception as e:
            logger.warning(f"Seniority fit calculation failed: {e}")
            return 0.5  # Default neutral score
    
    def _generate_fit_reasons(self, resume: ResumeProfile, job: JobPosting, 
                             cosine_score: float, skill_score: float) -> List[str]:
        """Generate reasons why the job fits.
        
        Args:
            resume: User resume/profile
            job: Job posting
            cosine_score: Cosine similarity score
            skill_score: Skill coverage score
            
        Returns:
            List of fit reasons
        """
        reasons = []
        
        try:
            # Skill-based reasons
            if skill_score > 0.7:
                reasons.append("Strong skill alignment with job requirements")
            elif skill_score > 0.5:
                reasons.append("Good skill overlap with job requirements")
            
            # Experience-based reasons
            if resume.experience:
                relevant_experience = [exp for exp in resume.experience 
                                     if any(skill.lower() in exp.title.lower() 
                                           for skill in job.skills.core)]
                if relevant_experience:
                    reasons.append(f"Relevant experience in {len(relevant_experience)} previous roles")
            
            # Location-based reasons
            if job.location.type.value == "remote" and resume.remote_preference:
                reasons.append("Remote work preference matches job location")
            
            # Industry-based reasons
            if job.industry and resume.industries:
                if any(industry.lower() in job.industry.lower() for industry in resume.industries):
                    reasons.append("Industry experience aligns with company focus")
            
            # Default reason if none generated
            if not reasons:
                reasons.append("General compatibility based on available information")
                
        except Exception as e:
            logger.warning(f"Fit reason generation failed: {e}")
            reasons.append("Compatibility assessment based on profile analysis")
        
        return reasons
    
    def _identify_skill_gaps(self, resume: ResumeProfile, job: JobPosting) -> List[str]:
        """Identify missing skills for the job.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            List of missing skills
        """
        try:
            missing_skills = []
            
            # Check core skills
            for skill in job.skills.core:
                if skill.lower() not in [s.lower() for s in resume.skills.core]:
                    missing_skills.append(skill)
            
            # Check framework skills
            for skill in job.skills.frameworks:
                if skill.lower() not in [s.lower() for s in resume.skills.frameworks]:
                    missing_skills.append(skill)
            
            # Check cloud skills
            for skill in job.skills.cloud:
                if skill.lower() not in [s.lower() for s in resume.skills.cloud]:
                    missing_skills.append(skill)
            
            # Limit to top missing skills
            return missing_skills[:5]
            
        except Exception as e:
            logger.warning(f"Skill gap identification failed: {e}")
            return ["Skills analysis unavailable"]
    
    def _extract_resume_text(self, resume: ResumeProfile) -> str:
        """Extract text content from resume for similarity calculation.
        
        Args:
            resume: User resume/profile
            
        Returns:
            Concatenated text content
        """
        text_parts = [resume.summary]
        
        # Add skills
        text_parts.extend(resume.skills.core)
        text_parts.extend(resume.skills.frameworks)
        text_parts.extend(resume.skills.cloud)
        text_parts.extend(resume.skills.tools)
        
        # Add experience descriptions
        for exp in resume.experience:
            text_parts.append(exp.description)
            text_parts.extend(exp.skills)
        
        return " ".join(text_parts)
    
    def _extract_job_text(self, job: JobPosting) -> str:
        """Extract text content from job posting for similarity calculation.
        
        Args:
            job: Job posting
            
        Returns:
            Concatenated text content
        """
        text_parts = [
            job.title,
            job.description,
            job.company
        ]
        
        # Add requirements and skills
        text_parts.extend(job.requirements)
        text_parts.extend(job.skills.core)
        text_parts.extend(job.skills.frameworks)
        text_parts.extend(job.skills.cloud)
        text_parts.extend(job.skills.tools)
        
        return " ".join(text_parts)
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Simple word overlap similarity
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            
            if not words1 or not words2:
                return 0.0
            
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            
            return len(intersection) / len(union)
            
        except Exception as e:
            logger.warning(f"Text similarity calculation failed: {e}")
            return 0.0
    
    def _estimate_experience_years(self, resume: ResumeProfile) -> float:
        """Estimate total years of experience from resume.
        
        Args:
            resume: User resume/profile
            
        Returns:
            Estimated years of experience
        """
        try:
            if not resume.experience:
                return 0.0
            
            total_years = 0.0
            for exp in resume.experience:
                if exp.current:
                    # For current position, estimate based on start date
                    years = (datetime.now(timezone.utc) - exp.start_date).days / 365.25
                else:
                    # For past positions, calculate exact duration
                    if exp.end_date:
                        years = (exp.end_date - exp.start_date).days / 365.25
                    else:
                        years = 1.0  # Default to 1 year if no end date
                
                total_years += years
            
            return total_years
            
        except Exception as e:
            logger.warning(f"Experience years estimation failed: {e}")
            return 2.0  # Default to 2 years
    
    def update_weights(self, new_weights: Dict[str, float]) -> None:
        """Update scoring weights.
        
        Args:
            new_weights: Dictionary of new weights
        """
        try:
            # Validate weights sum to 1.0
            total_weight = sum(new_weights.values())
            if abs(total_weight - 1.0) > 0.01:
                raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
            
            self.weights.update(new_weights)
            logger.info(f"Updated scoring weights: {new_weights}")
            
        except Exception as e:
            logger.error(f"Failed to update weights: {e}")
            raise Exception(f"Weight update failed: {e}")
    
    def get_scoring_weights(self) -> Dict[str, float]:
        """Get current scoring weights.
        
        Returns:
            Dictionary of current weights
        """
        return self.weights.copy()
