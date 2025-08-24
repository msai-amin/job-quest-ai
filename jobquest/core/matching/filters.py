"""Job filtering and search utilities."""

import logging
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime, timedelta

from ..schemas import JobPosting, LocationType, SeniorityLevel

logger = logging.getLogger(__name__)


class JobFilter:
    """Job filtering and search utilities."""
    
    def __init__(self):
        """Initialize the job filter."""
        self.filters = {}
        self.active_filters = set()
    
    def add_filter(self, name: str, filter_func: Callable[[JobPosting], bool], 
                  description: str = "") -> None:
        """Add a custom filter function.
        
        Args:
            name: Filter name
            filter_func: Function that takes a JobPosting and returns bool
            description: Filter description
        """
        self.filters[name] = {
            'function': filter_func,
            'description': description,
            'active': False
        }
        logger.info(f"Added filter: {name}")
    
    def enable_filter(self, name: str) -> None:
        """Enable a filter.
        
        Args:
            name: Filter name to enable
        """
        if name in self.filters:
            self.filters[name]['active'] = True
            self.active_filters.add(name)
            logger.info(f"Enabled filter: {name}")
        else:
            logger.warning(f"Filter not found: {name}")
    
    def disable_filter(self, name: str) -> None:
        """Disable a filter.
        
        Args:
            name: Filter name to disable
        """
        if name in self.filters:
            self.filters[name]['active'] = False
            self.active_filters.discard(name)
            logger.info(f"Disabled filter: {name}")
        else:
            logger.warning(f"Filter not found: {name}")
    
    def filter_jobs(self, jobs: List[JobPosting]) -> List[JobPosting]:
        """Apply all active filters to a list of jobs.
        
        Args:
            jobs: List of jobs to filter
            
        Returns:
            Filtered list of jobs
        """
        if not self.active_filters:
            return jobs
        
        filtered_jobs = []
        
        for job in jobs:
            include_job = True
            
            for filter_name in self.active_filters:
                if filter_name in self.filters:
                    filter_func = self.filters[filter_name]['function']
                    try:
                        if not filter_func(job):
                            include_job = False
                            break
                    except Exception as e:
                        logger.warning(f"Filter {filter_name} failed for job {job.id}: {e}")
                        # Include job if filter fails
                        continue
            
            if include_job:
                filtered_jobs.append(job)
        
        logger.info(f"Filtered {len(jobs)} jobs to {len(filtered_jobs)} using {len(self.active_filters)} filters")
        return filtered_jobs
    
    def get_filter_info(self) -> Dict[str, Any]:
        """Get information about all filters.
        
        Returns:
            Dictionary with filter information
        """
        filter_info = {}
        
        for name, filter_data in self.filters.items():
            filter_info[name] = {
                'description': filter_data['description'],
                'active': filter_data['active']
            }
        
        return filter_info
    
    def clear_filters(self) -> None:
        """Clear all active filters."""
        for filter_name in self.active_filters.copy():
            self.disable_filter(filter_name)
        logger.info("Cleared all filters")


# Built-in filter functions
def create_location_filter(location_types: List[LocationType]) -> Callable[[JobPosting], bool]:
    """Create a filter for specific location types.
    
    Args:
        location_types: List of allowed location types
        
    Returns:
        Filter function
    """
    def location_filter(job: JobPosting) -> bool:
        return job.location.type in location_types
    
    return location_filter


def create_seniority_filter(seniority_levels: List[SeniorityLevel]) -> Callable[[JobPosting], bool]:
    """Create a filter for specific seniority levels.
    
    Args:
        seniority_levels: List of allowed seniority levels
        
    Returns:
        Filter function
    """
    def seniority_filter(job: JobPosting) -> bool:
        return job.seniority in seniority_levels
    
    return seniority_filter


def create_salary_filter(min_salary: Optional[float] = None, 
                        max_salary: Optional[float] = None) -> Callable[[JobPosting], bool]:
    """Create a filter for salary ranges.
    
    Args:
        min_salary: Minimum salary (None for no lower bound)
        max_salary: Maximum salary (None for no upper bound)
        
    Returns:
        Filter function
    """
    def salary_filter(job: JobPosting) -> bool:
        if not job.salary:
            return False
        
        if min_salary is not None and job.salary.max and job.salary.max < min_salary:
            return False
        
        if max_salary is not None and job.salary.min and job.salary.min > max_salary:
            return False
        
        return True
    
    return salary_filter


def create_recency_filter(days: int) -> Callable[[JobPosting], bool]:
    """Create a filter for recent job postings.
    
    Args:
        days: Maximum days since posting
        
    Returns:
        Filter function
    """
    def recency_filter(job: JobPosting) -> bool:
        if not job.posted_at:
            return False
        
        cutoff_date = datetime.now() - timedelta(days=days)
        return job.posted_at >= cutoff_date
    
    return recency_filter


def create_skills_filter(required_skills: List[str], 
                        min_match_ratio: float = 0.5) -> Callable[[JobPosting], bool]:
    """Create a filter for required skills.
    
    Args:
        required_skills: List of required skills
        min_match_ratio: Minimum ratio of skills that must match
        
    Returns:
        Filter function
    """
    def skills_filter(job: JobPosting) -> bool:
        if not required_skills:
            return True
        
        # Get all job skills
        job_skills = set()
        job_skills.update(job.skills.core)
        job_skills.update(job.skills.frameworks)
        job_skills.update(job.skills.cloud)
        job_skills.update(job.skills.tools)
        
        # Convert to lowercase for comparison
        job_skills_lower = {skill.lower() for skill in job_skills}
        required_skills_lower = {skill.lower() for skill in required_skills}
        
        # Calculate match ratio
        matches = len(job_skills_lower.intersection(required_skills_lower))
        match_ratio = matches / len(required_skills)
        
        return match_ratio >= min_match_ratio
    
    return skills_filter


def create_company_filter(companies: List[str], exclude: bool = False) -> Callable[[JobPosting], bool]:
    """Create a filter for specific companies.
    
    Args:
        companies: List of company names
        exclude: If True, exclude these companies; if False, include only these
        
    Returns:
        Filter function
    """
    def company_filter(job: JobPosting) -> bool:
        company_match = job.company.lower() in [comp.lower() for comp in companies]
        return not company_match if exclude else company_match
    
    return company_filter


def create_industry_filter(industries: List[str]) -> Callable[[JobPosting], bool]:
    """Create a filter for specific industries.
    
    Args:
        industries: List of industries
        
    Returns:
        Filter function
    """
    def industry_filter(job: JobPosting) -> bool:
        if not job.industry:
            return False
        
        return job.industry.lower() in [ind.lower() for ind in industries]
    
    return industry_filter


def create_remote_filter(prefer_remote: bool = True) -> Callable[[JobPosting], bool]:
    """Create a filter for remote work preferences.
    
    Args:
        prefer_remote: If True, prefer remote jobs; if False, prefer onsite
        
    Returns:
        Filter function
    """
    def remote_filter(job: JobPosting) -> bool:
        if prefer_remote:
            return job.location.type in [LocationType.REMOTE, LocationType.HYBRID]
        else:
            return job.location.type == LocationType.ONSITE
    
    return remote_filter


def create_experience_filter(min_years: Optional[int] = None, 
                           max_years: Optional[int] = None) -> Callable[[JobPosting], bool]:
    """Create a filter for experience requirements.
    
    Args:
        min_years: Minimum years of experience
        max_years: Maximum years of experience
        
    Returns:
        Filter function
    """
    def experience_filter(job: JobPosting) -> bool:
        # Simple mapping of seniority to years
        seniority_years = {
            SeniorityLevel.JUNIOR: 0,
            SeniorityLevel.MID: 3,
            SeniorityLevel.SENIOR: 5,
            SeniorityLevel.LEAD: 8,
            SeniorityLevel.PRINCIPAL: 10
        }
        
        job_years = seniority_years.get(job.seniority, 3)
        
        if min_years is not None and job_years < min_years:
            return False
        
        if max_years is not None and job_years > max_years:
            return False
        
        return True
    
    return experience_filter


# Composite filters
def create_composite_filter(filters: List[Callable[[JobPosting], bool]], 
                          operator: str = "AND") -> Callable[[JobPosting], bool]:
    """Create a composite filter that combines multiple filters.
    
    Args:
        filters: List of filter functions
        operator: "AND" or "OR" to combine filters
        
    Returns:
        Composite filter function
    """
    def composite_filter(job: JobPosting) -> bool:
        if not filters:
            return True
        
        if operator == "AND":
            return all(filter_func(job) for filter_func in filters)
        elif operator == "OR":
            return any(filter_func(job) for filter_func in filters)
        else:
            raise ValueError(f"Unknown operator: {operator}")
    
    return composite_filter


def create_smart_filter(location_preference: Optional[LocationType] = None,
                       min_salary: Optional[float] = None,
                       max_salary: Optional[float] = None,
                       required_skills: Optional[List[str]] = None,
                       preferred_industries: Optional[List[str]] = None) -> Callable[[JobPosting], bool]:
    """Create a smart filter that combines multiple criteria with intelligent defaults.
    
    Args:
        location_preference: Preferred location type
        min_salary: Minimum salary
        max_salary: Maximum salary
        required_skills: Required skills
        preferred_industries: Preferred industries
        
    Returns:
        Smart filter function
    """
    filters = []
    
    # Location filter
    if location_preference:
        if location_preference == LocationType.REMOTE:
            filters.append(create_location_filter([LocationType.REMOTE, LocationType.HYBRID]))
        elif location_preference == LocationType.HYBRID:
            filters.append(create_location_filter([LocationType.HYBRID, LocationType.REMOTE]))
        else:
            filters.append(create_location_filter([LocationType.ONSITE, LocationType.HYBRID]))
    
    # Salary filter
    if min_salary or max_salary:
        filters.append(create_salary_filter(min_salary, max_salary))
    
    # Skills filter
    if required_skills:
        filters.append(create_skills_filter(required_skills, min_match_ratio=0.3))
    
    # Industry filter
    if preferred_industries:
        filters.append(create_industry_filter(preferred_industries))
    
    # Recency filter (prefer recent postings)
    filters.append(create_recency_filter(90))
    
    return create_composite_filter(filters, "AND")


# Utility functions
def get_filtered_jobs(jobs: List[JobPosting], 
                     filters: Dict[str, Any]) -> List[JobPosting]:
    """Apply multiple filters to a list of jobs.
    
    Args:
        jobs: List of jobs to filter
        filters: Dictionary of filter parameters
        
    Returns:
        Filtered list of jobs
    """
    job_filter = JobFilter()
    
    # Apply location filter
    if 'location_types' in filters:
        location_filter = create_location_filter(filters['location_types'])
        job_filter.add_filter('location', location_filter, 'Filter by location type')
        job_filter.enable_filter('location')
    
    # Apply seniority filter
    if 'seniority_levels' in filters:
        seniority_filter = create_seniority_filter(filters['seniority_levels'])
        job_filter.add_filter('seniority', seniority_filter, 'Filter by seniority level')
        job_filter.enable_filter('seniority')
    
    # Apply salary filter
    if 'salary_range' in filters:
        salary_filter = create_salary_filter(
            filters['salary_range'].get('min'),
            filters['salary_range'].get('max')
        )
        job_filter.add_filter('salary', salary_filter, 'Filter by salary range')
        job_filter.enable_filter('salary')
    
    # Apply skills filter
    if 'required_skills' in filters:
        skills_filter = create_skills_filter(
            filters['required_skills'],
            filters.get('min_skills_ratio', 0.5)
        )
        job_filter.add_filter('skills', skills_filter, 'Filter by required skills')
        job_filter.enable_filter('skills')
    
    # Apply recency filter
    if 'max_days_old' in filters:
        recency_filter = create_recency_filter(filters['max_days_old'])
        job_filter.add_filter('recency', recency_filter, 'Filter by posting recency')
        job_filter.enable_filter('recency')
    
    return job_filter.filter_jobs(jobs)
