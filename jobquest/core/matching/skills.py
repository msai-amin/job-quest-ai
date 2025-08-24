"""Skills analysis and comparison utilities."""

import logging
from typing import Dict, List, Any, Set
import re

from ..schemas import Skills

logger = logging.getLogger(__name__)


class SkillsAnalyzer:
    """Analyze and compare skills between candidates and jobs."""
    
    def __init__(self):
        """Initialize the skills analyzer."""
        # Skill normalization mappings
        self.skill_mappings = {
            # Programming languages
            'js': 'javascript',
            'ts': 'typescript',
            'c++': 'cpp',
            'c#': 'csharp',
            'golang': 'go',
            
            # Frameworks and libraries
            'react.js': 'react',
            'reactjs': 'react',
            'angular.js': 'angular',
            'angularjs': 'angular',
            'vue.js': 'vue',
            'vuejs': 'vue',
            'node.js': 'nodejs',
            'nodejs': 'nodejs',
            'express.js': 'express',
            'expressjs': 'express',
            'django': 'django',
            'flask': 'flask',
            'spring': 'spring',
            'spring boot': 'spring',
            'springboot': 'spring',
            
            # Cloud platforms
            'aws': 'amazon web services',
            'amazon web services': 'aws',
            'azure': 'microsoft azure',
            'microsoft azure': 'azure',
            'gcp': 'google cloud platform',
            'google cloud': 'google cloud platform',
            'google cloud platform': 'gcp',
            
            # Tools and technologies
            'git': 'git',
            'github': 'git',
            'gitlab': 'git',
            'kubernetes': 'k8s',
            'k8s': 'kubernetes',
            'docker': 'docker',
            'terraform': 'terraform',
            'ansible': 'ansible',
            'jenkins': 'jenkins'
        }
        
        # Skill categories and weights
        self.skill_categories = {
            'core': 1.0,      # Programming languages, core skills
            'frameworks': 0.8, # Frameworks and libraries
            'cloud': 0.7,     # Cloud platforms and infrastructure
            'tools': 0.6,     # Development tools and utilities
            'soft_skills': 0.4 # Soft skills and methodologies
        }
    
    def analyze_coverage(self, candidate_skills: Skills, job_skills: Skills) -> Dict[str, Any]:
        """Analyze skill coverage between candidate and job requirements.
        
        Args:
            candidate_skills: Candidate's skills
            job_skills: Job requirements
            
        Returns:
            Dictionary with coverage analysis
        """
        try:
            # Normalize skills
            normalized_candidate = self._normalize_skills(candidate_skills)
            normalized_job = self._normalize_skills(job_skills)
            
            # Calculate coverage for each category
            coverage_results = {}
            total_coverage = 0.0
            total_weight = 0.0
            
            for category in self.skill_categories:
                category_weight = self.skill_categories[category]
                
                candidate_category_skills = getattr(normalized_candidate, category, [])
                job_category_skills = getattr(normalized_job, category, [])
                
                if not job_category_skills:
                    coverage_results[category] = {
                        'coverage': 1.0,
                        'matched_skills': [],
                        'missing_skills': [],
                        'extra_skills': candidate_category_skills
                    }
                    continue
                
                # Calculate coverage
                matched_skills = self._find_matching_skills(candidate_category_skills, job_category_skills)
                missing_skills = [skill for skill in job_category_skills if skill not in matched_skills]
                extra_skills = [skill for skill in candidate_category_skills if skill not in matched_skills]
                
                coverage = len(matched_skills) / len(job_category_skills)
                
                coverage_results[category] = {
                    'coverage': coverage,
                    'matched_skills': matched_skills,
                    'missing_skills': missing_skills,
                    'extra_skills': extra_skills
                }
                
                # Weighted contribution to total
                total_coverage += coverage * category_weight
                total_weight += category_weight
            
            # Calculate overall coverage
            overall_coverage = total_coverage / total_weight if total_weight > 0 else 0.0
            
            return {
                'overall_coverage': overall_coverage,
                'category_coverage': coverage_results,
                'total_required_skills': sum(len(getattr(normalized_job, cat, [])) for cat in self.skill_categories),
                'total_matched_skills': sum(len(result['matched_skills']) for result in coverage_results.values()),
                'total_missing_skills': sum(len(result['missing_skills']) for result in coverage_results.values())
            }
            
        except Exception as e:
            logger.error(f"Skills coverage analysis failed: {e}")
            return {
                'overall_coverage': 0.0,
                'category_coverage': {},
                'error': str(e)
            }
    
    def find_skill_gaps(self, candidate_skills: Skills, job_skills: Skills) -> Dict[str, List[str]]:
        """Find specific skill gaps between candidate and job.
        
        Args:
            candidate_skills: Candidate's skills
            job_skills: Job requirements
            
        Returns:
            Dictionary mapping categories to missing skills
        """
        try:
            coverage_analysis = self.analyze_coverage(candidate_skills, job_skills)
            
            gaps = {}
            for category, result in coverage_analysis.get('category_coverage', {}).items():
                if result['missing_skills']:
                    gaps[category] = result['missing_skills']
            
            return gaps
            
        except Exception as e:
            logger.error(f"Skill gap analysis failed: {e}")
            return {}
    
    def calculate_skill_overlap(self, skills1: Skills, skills2: Skills) -> float:
        """Calculate overall skill overlap between two skill sets.
        
        Args:
            skills1: First skill set
            skills2: Second skill set
            
        Returns:
            Overlap score between 0 and 1
        """
        try:
            # Get all skills from both sets
            all_skills1 = self._get_all_skills(skills1)
            all_skills2 = self._get_all_skills(skills2)
            
            if not all_skills1 or not all_skills2:
                return 0.0
            
            # Calculate Jaccard similarity
            intersection = len(all_skills1.intersection(all_skills2))
            union = len(all_skills1.union(all_skills2))
            
            return intersection / union if union > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Skill overlap calculation failed: {e}")
            return 0.0
    
    def suggest_skill_improvements(self, candidate_skills: Skills, job_skills: Skills) -> Dict[str, Any]:
        """Suggest skills to improve for better job fit.
        
        Args:
            candidate_skills: Candidate's current skills
            job_skills: Job requirements
            
        Returns:
            Dictionary with improvement suggestions
        """
        try:
            gaps = self.find_skill_gaps(candidate_skills, job_skills)
            
            suggestions = {
                'critical_skills': [],
                'important_skills': [],
                'nice_to_have': [],
                'learning_path': []
            }
            
            # Categorize missing skills by importance
            for category, missing_skills in gaps.items():
                category_weight = self.skill_categories.get(category, 0.5)
                
                for skill in missing_skills:
                    if category_weight >= 0.8:
                        suggestions['critical_skills'].append({
                            'skill': skill,
                            'category': category,
                            'priority': 'high',
                            'estimated_time': '2-4 months'
                        })
                    elif category_weight >= 0.6:
                        suggestions['important_skills'].append({
                            'skill': skill,
                            'category': category,
                            'priority': 'medium',
                            'estimated_time': '1-3 months'
                        })
                    else:
                        suggestions['nice_to_have'].append({
                            'skill': skill,
                            'category': category,
                            'priority': 'low',
                            'estimated_time': '2-6 weeks'
                        })
            
            # Generate learning path
            suggestions['learning_path'] = self._generate_learning_path(suggestions)
            
            return suggestions
            
        except Exception as e:
            logger.error(f"Skill improvement suggestions failed: {e}")
            return {'error': str(e)}
    
    def _normalize_skills(self, skills: Skills) -> Skills:
        """Normalize skills for better comparison.
        
        Args:
            skills: Skills to normalize
            
        Returns:
            Normalized skills
        """
        try:
            normalized = Skills()
            
            # Normalize each category
            for category in ['core', 'frameworks', 'cloud', 'tools', 'soft_skills']:
                category_skills = getattr(skills, category, [])
                normalized_skills = []
                
                for skill in category_skills:
                    normalized_skill = self._normalize_skill_name(skill)
                    if normalized_skill:
                        normalized_skills.append(normalized_skill)
                
                # Remove duplicates and set
                setattr(normalized, category, list(set(normalized_skills)))
            
            return normalized
            
        except Exception as e:
            logger.error(f"Skills normalization failed: {e}")
            return skills
    
    def _normalize_skill_name(self, skill: str) -> str:
        """Normalize a single skill name.
        
        Args:
            skill: Skill name to normalize
            
        Returns:
            Normalized skill name
        """
        try:
            # Convert to lowercase and remove extra whitespace
            normalized = skill.lower().strip()
            
            # Remove common variations
            normalized = re.sub(r'[^\w\s]', '', normalized)
            normalized = re.sub(r'\s+', ' ', normalized)
            
            # Apply mappings
            if normalized in self.skill_mappings:
                normalized = self.skill_mappings[normalized]
            
            return normalized
            
        except Exception as e:
            logger.warning(f"Skill name normalization failed for '{skill}': {e}")
            return skill.lower().strip()
    
    def _find_matching_skills(self, candidate_skills: List[str], job_skills: List[str]) -> List[str]:
        """Find matching skills between candidate and job.
        
        Args:
            candidate_skills: Candidate's skills
            job_skills: Job requirements
            
        Returns:
            List of matching skills
        """
        try:
            # Use fuzzy matching for better results
            matched = []
            
            for job_skill in job_skills:
                for candidate_skill in candidate_skills:
                    if self._skills_match(job_skill, candidate_skill):
                        matched.append(job_skill)
                        break
            
            return matched
            
        except Exception as e:
            logger.error(f"Skill matching failed: {e}")
            return []
    
    def _skills_match(self, skill1: str, skill2: str) -> bool:
        """Check if two skills match (with fuzzy matching).
        
        Args:
            skill1: First skill
            skill2: Second skill
            
        Returns:
            True if skills match
        """
        try:
            # Exact match
            if skill1.lower() == skill2.lower():
                return True
            
            # Check if one is contained in the other
            if skill1.lower() in skill2.lower() or skill2.lower() in skill1.lower():
                return True
            
            # Check for common abbreviations
            if self._are_abbreviations(skill1, skill2):
                return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Skill matching check failed: {e}")
            return False
    
    def _are_abbreviations(self, skill1: str, skill2: str) -> bool:
        """Check if two skills are abbreviations of each other.
        
        Args:
            skill1: First skill
            skill2: Second skill
            
        Returns:
            True if skills are abbreviations
        """
        try:
            # Common abbreviation patterns
            abbreviations = {
                'javascript': 'js',
                'typescript': 'ts',
                'python': 'py',
                'java': 'java',
                'c++': 'cpp',
                'c#': 'csharp',
                'golang': 'go',
                'kubernetes': 'k8s',
                'amazon web services': 'aws',
                'microsoft azure': 'azure',
                'google cloud platform': 'gcp'
            }
            
            skill1_lower = skill1.lower()
            skill2_lower = skill2.lower()
            
            # Check if one is the abbreviation of the other
            for full_name, abbrev in abbreviations.items():
                if (skill1_lower == full_name and skill2_lower == abbrev) or \
                   (skill1_lower == abbrev and skill2_lower == full_name):
                    return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Abbreviation check failed: {e}")
            return False
    
    def _get_all_skills(self, skills: Skills) -> Set[str]:
        """Get all skills from a Skills object as a set.
        
        Args:
            skills: Skills object
            
        Returns:
            Set of all skills
        """
        try:
            all_skills = set()
            
            for category in ['core', 'frameworks', 'cloud', 'tools', 'soft_skills']:
                category_skills = getattr(skills, category, [])
                all_skills.update(category_skills)
            
            return all_skills
            
        except Exception as e:
            logger.error(f"Failed to get all skills: {e}")
            return set()
    
    def _generate_learning_path(self, suggestions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate a structured learning path.
        
        Args:
            suggestions: Skill improvement suggestions
            
        Returns:
            List of learning phases
        """
        try:
            learning_path = []
            
            # Phase 1: Critical skills
            if suggestions['critical_skills']:
                learning_path.append({
                    'phase': 'Foundation (Critical Skills)',
                    'skills': [item['skill'] for item in suggestions['critical_skills']],
                    'duration': '2-4 months',
                    'priority': 'highest',
                    'description': 'Focus on these skills first as they are essential for the role'
                })
            
            # Phase 2: Important skills
            if suggestions['important_skills']:
                learning_path.append({
                    'phase': 'Core Competency (Important Skills)',
                    'skills': [item['skill'] for item in suggestions['important_skills']],
                    'duration': '1-3 months',
                    'priority': 'high',
                    'description': 'Build core competency in these areas'
                })
            
            # Phase 3: Nice to have
            if suggestions['nice_to_have']:
                learning_path.append({
                    'phase': 'Enhancement (Nice to Have)',
                    'skills': [item['skill'] for item in suggestions['nice_to_have']],
                    'duration': '2-6 weeks',
                    'priority': 'medium',
                    'description': 'Enhance your profile with these additional skills'
                })
            
            return learning_path
            
        except Exception as e:
            logger.error(f"Learning path generation failed: {e}")
            return []
