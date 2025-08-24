"""Job posting normalizer for structured data extraction."""

import logging
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

from ..schemas import JobPosting, Location, LocationType, Salary, Skills, SeniorityLevel

logger = logging.getLogger(__name__)


class JobNormalizer:
    """Normalize job postings from various sources into structured format."""
    
    def __init__(self):
        """Initialize the job normalizer."""
        # Common skill patterns
        self.skill_patterns = {
            'programming': [
                r'\bpython\b', r'\bjava\b', r'\bjavascript\b', r'\btypescript\b',
                r'\bc\+\+\b', r'\bc#\b', r'\bgo\b', r'\brust\b', r'\bphp\b',
                r'\bruby\b', r'\bswift\b', r'\bkotlin\b', r'\bscala\b'
            ],
            'frameworks': [
                r'\bdjango\b', r'\bflask\b', r'\bspring\b', r'\breact\b',
                r'\bangular\b', r'\bvue\b', r'\bnode\.js\b', r'\bexpress\b',
                r'\blaravel\b', r'\bruby on rails\b', r'\basp\.net\b'
            ],
            'databases': [
                r'\bmysql\b', r'\bpostgresql\b', r'\bmongodb\b', r'\bredis\b',
                r'\bcassandra\b', r'\boracle\b', r'\bsql server\b', r'\bsqlite\b'
            ],
            'cloud': [
                r'\baws\b', r'\bazure\b', r'\bgoogle cloud\b', r'\bkubernetes\b',
                r'\bdocker\b', r'\bterraform\b', r'\bansible\b', r'\bjenkins\b'
            ],
            'tools': [
                r'\bgit\b', r'\bgithub\b', r'\bgitlab\b', r'\bjira\b',
                r'\bconfluence\b', r'\bslack\b', r'\bfigma\b', r'\bpostman\b'
            ]
        }
        
        # Seniority level patterns
        self.seniority_patterns = {
            SeniorityLevel.JUNIOR: [
                r'\bjunior\b', r'\bentry\b', r'\bentry-level\b', r'\bgraduate\b',
                r'\b0-2\s*years?\b', r'\b1-3\s*years?\b', r'\bfresh\b'
            ],
            SeniorityLevel.MID: [
                r'\bmid\b', r'\bmiddle\b', r'\bintermediate\b', r'\b3-5\s*years?\b',
                r'\b2-5\s*years?\b', r'\bmid-level\b'
            ],
            SeniorityLevel.SENIOR: [
                r'\bsenior\b', r'\b5\+?\s*years?\b', r'\b5-8\s*years?\b',
                r'\b8\+?\s*years?\b', r'\bexperienced\b'
            ],
            SeniorityLevel.LEAD: [
                r'\blead\b', r'\bteam lead\b', r'\btechnical lead\b',
                r'\bproject lead\b', r'\bmentor\b'
            ],
            SeniorityLevel.PRINCIPAL: [
                r'\bprincipal\b', r'\barchitect\b', r'\btech lead\b',
                r'\b10\+?\s*years?\b', r'\bexpert\b'
            ]
        }
        
        # Location type patterns
        self.location_patterns = {
            LocationType.REMOTE: [
                r'\bremote\b', r'\bwork from home\b', r'\bwfh\b',
                r'\btelecommute\b', r'\bvirtual\b'
            ],
            LocationType.HYBRID: [
                r'\bhybrid\b', r'\bpartially remote\b', r'\bflexible\b',
                r'\bremote first\b', r'\bremote-friendly\b'
            ],
            LocationType.ONSITE: [
                r'\bonsite\b', r'\bon-site\b', r'\bin-office\b',
                r'\bworkplace\b', r'\boffice\b'
            ]
        }
    
    def normalize_job(self, raw_data: Dict[str, Any], source_type: str = "unknown") -> JobPosting:
        """Normalize raw job data into structured JobPosting.
        
        Args:
            raw_data: Raw job data dictionary
            source_type: Type of source (e.g., "indeed", "linkedin", "custom")
            
        Returns:
            Normalized JobPosting object
        """
        try:
            # Extract basic fields
            job_id = self._extract_job_id(raw_data, source_type)
            title = self._extract_title(raw_data)
            company = self._extract_company(raw_data)
            location = self._extract_location(raw_data)
            posted_at = self._extract_posted_date(raw_data)
            salary = self._extract_salary(raw_data)
            description = self._extract_description(raw_data)
            
            # Extract requirements and skills
            requirements = self._extract_requirements(raw_data, description)
            nice_to_have = self._extract_nice_to_have(raw_data, description)
            skills = self._extract_skills(description, requirements, nice_to_have)
            
            # Determine seniority level
            seniority = self._determine_seniority(description, requirements)
            
            # Extract additional metadata
            source_url = raw_data.get('url') or raw_data.get('source_url')
            industry = raw_data.get('industry') or self._extract_industry(description)
            employment_type = raw_data.get('employment_type') or self._extract_employment_type(description)
            
            return JobPosting(
                id=job_id,
                title=title,
                company=company,
                location=location,
                posted_at=posted_at,
                salary=salary,
                requirements=requirements,
                nice_to_have=nice_to_have,
                description=description,
                skills=skills,
                seniority=seniority,
                source_url=source_url,
                industry=industry,
                employment_type=employment_type
            )
            
        except Exception as e:
            logger.error(f"Failed to normalize job data: {e}")
            raise Exception(f"Job normalization failed: {e}")
    
    def _extract_job_id(self, data: Dict[str, Any], source_type: str) -> str:
        """Extract unique job identifier."""
        # Try various ID fields
        for field in ['id', 'job_id', 'posting_id', 'position_id']:
            if field in data and data[field]:
                return str(data[field])
        
        # Generate ID from title and company if no ID found
        title = data.get('title', 'unknown')
        company = data.get('company', 'unknown')
        return f"{source_type}_{company}_{title}".replace(' ', '_').lower()[:50]
    
    def _extract_title(self, data: Dict[str, Any]) -> str:
        """Extract job title."""
        title = data.get('title') or data.get('job_title') or data.get('position')
        if not title:
            raise ValueError("Job title is required")
        return title.strip()
    
    def _extract_company(self, data: Dict[str, Any]) -> str:
        """Extract company name."""
        company = data.get('company') or data.get('employer') or data.get('organization')
        if not company:
            raise ValueError("Company name is required")
        return company.strip()
    
    def _extract_location(self, data: Dict[str, Any]) -> Location:
        """Extract location information."""
        location_data = data.get('location', {})
        
        if isinstance(location_data, str):
            # Parse string location
            return self._parse_location_string(location_data)
        elif isinstance(location_data, dict):
            # Use structured location data
            return Location(
                type=location_data.get('type', LocationType.ONSITE),
                city=location_data.get('city'),
                state=location_data.get('state'),
                country=location_data.get('country'),
                timezone=location_data.get('timezone')
            )
        else:
            # Default to onsite if no location info
            return Location(type=LocationType.ONSITE)
    
    def _parse_location_string(self, location_str: str) -> Location:
        """Parse location string to determine type and extract city/state."""
        location_str = location_str.lower().strip()
        
        # Determine location type
        location_type = LocationType.ONSITE
        for loc_type, patterns in self.location_patterns.items():
            if any(re.search(pattern, location_str) for pattern in patterns):
                location_type = loc_type
                break
        
        # Extract city/state from common patterns
        city = None
        state = None
        
        # Look for city, state patterns
        city_state_match = re.search(r'([^,]+),\s*([A-Z]{2})', location_str)
        if city_state_match:
            city = city_state_match.group(1).strip()
            state = city_state_match.group(2).strip()
        
        return Location(
            type=location_type,
            city=city,
            state=state,
            country="US"  # Default to US, could be enhanced
        )
    
    def _extract_posted_date(self, data: Dict[str, Any]) -> datetime:
        """Extract job posting date."""
        posted_date = data.get('posted_at') or data.get('date_posted') or data.get('created_at')
        
        if isinstance(posted_date, datetime):
            return posted_date
        elif isinstance(posted_date, str):
            # Try to parse various date formats
            for fmt in ['%Y-%m-%d', '%Y-%m-%dT%H:%M:%S', '%m/%d/%Y', '%d/%m/%Y']:
                try:
                    return datetime.strptime(posted_date, fmt)
                except ValueError:
                    continue
        
        # Default to current time if no date found
        return datetime.now(timezone.utc)
    
    def _extract_salary(self, data: Dict[str, Any]) -> Optional[Salary]:
        """Extract salary information."""
        salary_data = data.get('salary', {})
        
        if isinstance(salary_data, dict):
            return Salary(
                min=salary_data.get('min'),
                max=salary_data.get('max'),
                currency=salary_data.get('currency', 'USD'),
                period=salary_data.get('period', 'yearly')
            )
        elif isinstance(salary_data, str):
            # Parse salary string (e.g., "$50,000 - $80,000")
            return self._parse_salary_string(salary_data)
        
        return None
    
    def _parse_salary_string(self, salary_str: str) -> Optional[Salary]:
        """Parse salary string to extract min/max values."""
        # Remove currency symbols and normalize
        salary_str = re.sub(r'[$,]', '', salary_str)
        
        # Look for range patterns
        range_match = re.search(r'(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)', salary_str)
        if range_match:
            min_val = float(range_match.group(1))
            max_val = float(range_match.group(2))
            return Salary(min=min_val, max=max_val)
        
        # Look for single value
        single_match = re.search(r'(\d+(?:\.\d+)?)', salary_str)
        if single_match:
            val = float(single_match.group(1))
            return Salary(min=val, max=val)
        
        return None
    
    def _extract_description(self, data: Dict[str, Any]) -> str:
        """Extract job description."""
        description = data.get('description') or data.get('job_description') or data.get('summary')
        if not description:
            raise ValueError("Job description is required")
        return description.strip()
    
    def _extract_requirements(self, data: Dict[str, Any], description: str) -> List[str]:
        """Extract required skills and experience."""
        requirements = data.get('requirements', [])
        
        if isinstance(requirements, list):
            return [str(req).strip() for req in requirements if req]
        elif isinstance(requirements, str):
            # Split by common delimiters
            return [req.strip() for req in re.split(r'[•\-\*\n]', requirements) if req.strip()]
        
        # Try to extract from description if no explicit requirements
        return self._extract_requirements_from_text(description, "requirements")
    
    def _extract_nice_to_have(self, data: Dict[str, Any], description: str) -> List[str]:
        """Extract preferred/nice-to-have skills."""
        nice_to_have = data.get('nice_to_have', []) or data.get('preferred', [])
        
        if isinstance(nice_to_have, list):
            return [str(skill).strip() for skill in nice_to_have if skill]
        elif isinstance(nice_to_have, str):
            return [skill.strip() for skill in re.split(r'[•\-\*\n]', nice_to_have) if skill.strip()]
        
        # Try to extract from description
        return self._extract_requirements_from_text(description, "preferred")
    
    def _extract_requirements_from_text(self, text: str, requirement_type: str) -> List[str]:
        """Extract requirements from job description text."""
        requirements = []
        
        # Look for common requirement section headers
        patterns = {
            "requirements": [
                r'requirements?:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)',
                r'qualifications?:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)',
                r'what you\'ll need:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)'
            ],
            "preferred": [
                r'preferred:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)',
                r'nice to have:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)',
                r'bonus:?\s*\n(.*?)(?=\n\s*\n|\n\s*[A-Z]|\Z)'
            ]
        }
        
        for pattern in patterns.get(requirement_type, []):
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                # Split by bullet points or newlines
                items = re.split(r'[•\-\*\n]', match)
                for item in items:
                    item = item.strip()
                    if item and len(item) > 10:  # Filter out very short items
                        requirements.append(item)
        
        return requirements[:10]  # Limit to top 10 requirements
    
    def _extract_skills(self, description: str, requirements: List[str], nice_to_have: List[str]) -> Skills:
        """Extract and categorize skills from job description."""
        all_text = f"{description} {' '.join(requirements)} {' '.join(nice_to_have)}"
        all_text = all_text.lower()
        
        skills = Skills()
        
        # Extract skills by category
        for category, patterns in self.skill_patterns.items():
            found_skills = set()
            for pattern in patterns:
                matches = re.findall(pattern, all_text)
                found_skills.update(matches)
            
            # Set skills to the appropriate category
            if category == 'programming':
                skills.core = list(found_skills)
            elif category == 'frameworks':
                skills.frameworks = list(found_skills)
            elif category == 'cloud':
                skills.cloud = list(found_skills)
            elif category == 'tools':
                skills.tools = list(found_skills)
        
        return skills
    
    def _determine_seniority(self, description: str, requirements: List[str]) -> SeniorityLevel:
        """Determine job seniority level from description and requirements."""
        all_text = f"{description} {' '.join(requirements)}".lower()
        
        # Check for explicit seniority indicators
        for level, patterns in self.seniority_patterns.items():
            if any(re.search(pattern, all_text) for pattern in patterns):
                return level
        
        # Default to mid-level if no clear indicator
        return SeniorityLevel.MID
    
    def _extract_industry(self, description: str) -> Optional[str]:
        """Extract industry from job description."""
        # Common industry keywords
        industries = [
            'technology', 'healthcare', 'finance', 'education', 'retail',
            'manufacturing', 'consulting', 'media', 'entertainment', 'nonprofit'
        ]
        
        description_lower = description.lower()
        for industry in industries:
            if industry in description_lower:
                return industry.title()
        
        return None
    
    def _extract_employment_type(self, description: str) -> Optional[str]:
        """Extract employment type from description."""
        description_lower = description.lower()
        
        if any(term in description_lower for term in ['full-time', 'full time', 'permanent']):
            return 'full-time'
        elif any(term in description_lower for term in ['part-time', 'part time']):
            return 'part-time'
        elif any(term in description_lower for term in ['contract', 'contractor', 'freelance']):
            return 'contract'
        elif any(term in description_lower for term in ['internship', 'intern']):
            return 'internship'
        
        return None
