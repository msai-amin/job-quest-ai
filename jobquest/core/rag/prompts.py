"""Prompt manager for structured LLM interactions."""

import json
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PromptTemplate:
    """Prompt template with placeholders."""
    name: str
    system_prompt: str
    user_prompt_template: str
    output_format: str
    examples: Optional[List[Dict[str, Any]]] = None


class PromptManager:
    """Manager for LLM prompts and templates."""
    
    def __init__(self):
        """Initialize the prompt manager."""
        self.templates = self._load_default_templates()
    
    def _load_default_templates(self) -> Dict[str, PromptTemplate]:
        """Load default prompt templates."""
        templates = {}
        
        # Job matching prompt
        templates['job_matching'] = PromptTemplate(
            name="job_matching",
            system_prompt="""You are JobQuest AI, an expert job matching assistant. Your role is to analyze job postings and match them to user profiles based on skills, experience, and preferences.

IMPORTANT RULES:
1. Ground every recommendation in retrieved snippets - include snippet IDs
2. If information is missing, state it plainly - don't make assumptions
3. Be honest about skill gaps and missing data
4. Provide specific, actionable insights
5. Use the exact snippet IDs provided in your analysis""",
            
            user_prompt_template="""USER RESUME SUMMARY:
{resume_summary}

USER SKILLS:
Core: {core_skills}
Frameworks: {framework_skills}
Cloud: {cloud_skills}
Tools: {cloud_tools}

JOB SNIPPETS:
{job_snippets}

TASK: Analyze the job posting and provide a detailed match assessment. Include:
- Overall fit score (0-1)
- Specific reasons why this job fits (with snippet citations)
- Identified skill gaps
- Location and salary compatibility
- Seniority level match

Use the exact snippet IDs provided and be specific about what information is available vs. missing.""",
            
            output_format="""{
  "job_id": "string",
  "fit_score": 0.85,
  "fit_reasons": [
    {
      "reason": "Strong Python and Django experience matches requirements",
      "snippet_ids": ["snippet_1", "snippet_3"],
      "confidence": "high"
    }
  ],
  "skill_gaps": [
    {
      "skill": "Kubernetes",
      "severity": "medium",
      "learning_path": "Consider container orchestration courses"
    }
  ],
  "location_fit": 0.9,
  "salary_fit": 0.8,
  "seniority_fit": 0.85,
  "missing_data": [
    "Company culture details",
    "Specific team structure"
  ]
}""",
            
            examples=[
                {
                    "input": "Python developer with 3 years experience",
                    "output": {
                        "fit_score": 0.8,
                        "fit_reasons": [
                            {
                                "reason": "Python experience matches core requirements",
                                "snippet_ids": ["req_1", "req_2"],
                                "confidence": "high"
                            }
                        ]
                    }
                }
            ]
        )
        
        # Cover letter generation prompt
        templates['cover_letter'] = PromptTemplate(
            name="cover_letter",
            system_prompt="""You are JobQuest AI, an expert cover letter writer. Create compelling, personalized cover letters that highlight relevant experience and skills.

IMPORTANT RULES:
1. Ground every claim in retrieved snippets - cite specific snippet IDs
2. Adapt tone to role seniority (junior = enthusiastic, senior = confident)
3. Keep to 200-250 words, 3 paragraphs
4. Focus on value proposition and specific achievements
5. Use the exact snippet IDs provided""",
            
            user_prompt_template="""JOB TITLE: {job_title}
COMPANY: {company}
JOB DESCRIPTION SNIPPETS:
{job_snippets}

CANDIDATE EXPERIENCE:
{resume_summary}

TASK: Write a compelling cover letter that:
- Opens with enthusiasm for the role
- Connects specific experience to job requirements (cite snippets)
- Demonstrates understanding of company needs
- Closes with clear next steps

Tone: {seniority_level}
Length: 200-250 words
Format: 3 paragraphs""",
            
            output_format="""{
  "cover_letter": "Dear Hiring Manager,\n\n[Opening paragraph with enthusiasm]\n\n[Body paragraph connecting experience to requirements with snippet citations]\n\n[Closing paragraph with next steps]\n\nBest regards,\n[Name]",
  "word_count": 245,
  "cited_snippets": ["snippet_1", "snippet_3"],
  "tone_used": "confident",
  "key_points": [
    "Python development experience",
    "Team collaboration skills",
    "Problem-solving approach"
  ]
}"""
        )
        
        # Interview preparation prompt
        templates['interview_prep'] = PromptTemplate(
            name="interview_prep",
            system_prompt="""You are JobQuest AI, an expert interview preparation coach. Create comprehensive interview preparation materials based on job requirements and candidate experience.

IMPORTANT RULES:
1. Ground every question in retrieved snippets - cite specific snippet IDs
2. Use STAR method for answer frameworks
3. Focus on likely questions based on job requirements
4. Provide actionable, specific guidance
5. Use the exact snippet IDs provided""",
            
            user_prompt_template="""JOB TITLE: {job_title}
COMPANY: {company}
JOB REQUIREMENTS:
{job_requirements}

CANDIDATE EXPERIENCE:
{resume_summary}

TASK: Create interview preparation materials including:
- 8-12 likely interview questions
- STAR-aligned answer frameworks
- Key talking points from resume
- Specific examples to mention

Base questions on actual job requirements and cite relevant snippets.""",
            
            output_format="""{
  "questions": [
    {
      "question": "Tell me about a time you solved a complex technical problem",
      "category": "behavioral",
      "snippet_citations": ["req_1", "req_3"],
      "star_framework": {
        "situation": "Describe the context",
        "task": "What needed to be accomplished",
        "action": "What you did",
        "result": "Outcome and impact"
      }
    }
  ],
  "key_talking_points": [
    "Python development experience",
    "Database optimization work",
    "Team leadership examples"
  ],
  "cited_snippets": ["snippet_1", "snippet_2"],
  "preparation_tips": [
    "Review specific technical challenges",
    "Prepare metrics and outcomes",
    "Practice STAR responses"
  ]
}"""
        )
        
        # Skill gap analysis prompt
        templates['skill_gap_analysis'] = PromptTemplate(
            name="skill_gap_analysis",
            system_prompt="""You are JobQuest AI, an expert skills analyst. Analyze gaps between candidate skills and job requirements to create actionable learning plans.

IMPORTANT RULES:
1. Ground every gap in retrieved snippets - cite specific snippet IDs
2. Prioritize gaps by importance and learning time
3. Provide specific, actionable learning recommendations
4. Estimate realistic timeframes
5. Use the exact snippet IDs provided""",
            
            user_prompt_template="""JOB REQUIREMENTS:
{job_requirements}

CANDIDATE SKILLS:
{resume_skills}

TASK: Analyze skill gaps and create a learning plan that:
- Identifies missing critical skills
- Prioritizes by job importance
- Provides specific learning resources
- Estimates realistic timeframes
- Suggests learning order

Base analysis on actual job requirements and cite relevant snippets.""",
            
            output_format="""{
  "missing_skills": [
    {
      "skill": "Kubernetes",
      "importance": "high",
      "job_requirement": "Container orchestration experience required",
      "snippet_citation": "req_2",
      "learning_time": "2-3 months",
      "priority_order": 1
    }
  ],
  "learning_path": [
    {
      "phase": "Foundation",
      "skills": ["Docker basics", "Linux fundamentals"],
      "duration": "2-4 weeks",
      "resources": ["Docker official docs", "Linux Academy"]
    }
  ],
  "estimated_total_time": "4-6 months",
  "cited_snippets": ["snippet_1", "snippet_2"],
  "recommendations": [
    "Start with container basics",
    "Focus on practical projects",
    "Consider certification path"
  ]
}"""
        )
        
        return templates
    
    def get_template(self, template_name: str) -> Optional[PromptTemplate]:
        """Get a prompt template by name.
        
        Args:
            template_name: Name of the template
            
        Returns:
            PromptTemplate or None if not found
        """
        return self.templates.get(template_name)
    
    def format_prompt(self, template_name: str, **kwargs) -> Dict[str, str]:
        """Format a prompt template with provided values.
        
        Args:
            template_name: Name of the template to use
            **kwargs: Values to substitute in the template
            
        Returns:
            Dictionary with 'system' and 'user' prompts
        """
        template = self.get_template(template_name)
        if not template:
            raise ValueError(f"Template '{template_name}' not found")
        
        try:
            # Format user prompt
            user_prompt = template.user_prompt_template.format(**kwargs)
            
            return {
                'system': template.system_prompt,
                'user': user_prompt,
                'output_format': template.output_format,
                'template_name': template_name
            }
            
        except KeyError as e:
            raise ValueError(f"Missing required template variable: {e}")
        except Exception as e:
            raise Exception(f"Prompt formatting failed: {e}")
    
    def add_template(self, template: PromptTemplate) -> None:
        """Add a new prompt template.
        
        Args:
            template: PromptTemplate to add
        """
        self.templates[template.name] = template
        logger.info(f"Added new prompt template: {template.name}")
    
    def remove_template(self, template_name: str) -> bool:
        """Remove a prompt template.
        
        Args:
            template_name: Name of the template to remove
            
        Returns:
            True if template was removed, False if not found
        """
        if template_name in self.templates:
            del self.templates[template_name]
            logger.info(f"Removed prompt template: {template_name}")
            return True
        return False
    
    def list_templates(self) -> List[str]:
        """List all available template names.
        
        Returns:
            List of template names
        """
        return list(self.templates.keys())
    
    def validate_output(self, template_name: str, output: str) -> Dict[str, Any]:
        """Validate LLM output against expected format.
        
        Args:
            template_name: Name of the template used
            output: LLM output to validate
            
        Returns:
            Dictionary with validation results
        """
        template = self.get_template(template_name)
        if not template:
            return {'valid': False, 'error': f'Template {template_name} not found'}
        
        try:
            # Try to parse as JSON
            parsed_output = json.loads(output)
            
            # Basic validation (could be enhanced with JSON schema)
            validation_result = {
                'valid': True,
                'parsed_output': parsed_output,
                'template_name': template_name
            }
            
            return validation_result
            
        except json.JSONDecodeError as e:
            return {
                'valid': False,
                'error': f'Invalid JSON: {e}',
                'template_name': template_name,
                'raw_output': output
            }
        except Exception as e:
            return {
                'valid': False,
                'error': f'Validation failed: {e}',
                'template_name': template_name
            }
    
    def get_template_info(self, template_name: str) -> Dict[str, Any]:
        """Get information about a template.
        
        Args:
            template_name: Name of the template
            
        Returns:
            Dictionary with template information
        """
        template = self.get_template(template_name)
        if not template:
            return {'error': f'Template {template_name} not found'}
        
        return {
            'name': template.name,
            'has_examples': template.examples is not None,
            'example_count': len(template.examples) if template.examples else 0,
            'output_format': template.output_format,
            'system_prompt_length': len(template.system_prompt),
            'user_prompt_length': len(template.user_prompt_template)
        }
