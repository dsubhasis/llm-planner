import anthropic
import json
import re
from typing import Dict, List, Any, Optional
from datetime import datetime


class JSONChainOfThoughtGenerator:
    def __init__(self, api_key: str):
        self.client = anthropic.Anthropic(api_key=api_key)

    def generate_json_cot(self, query: str) -> Dict[str, Any]:
        """Generate chain of thought in structured JSON format"""

        analysis_prompt = f"""
        Analyze this query and break down your reasoning process step by step.

        Query: "{query}"

        Provide your analysis in this structured format:

        QUERY_ANALYSIS:
        - Query type: [classification]
        - Complexity level: [low/medium/high]
        - Information needed: [what data is required]
        - Tools required: [web search, calculations, etc.]
        - Approach rationale: [why this approach]
        - Ambiguity reason: [where is the main ambiguity reason]

        EXECUTION_STRATEGY:
        - Step 1: [action] - Reasoning: [why this step]
        - Step 2: [action] - Reasoning: [why this step]  
        - Step 3: [action] - Reasoning: [why this step]

        INFORMATION_PROCESSING:
        - Data extraction: [what to extract]
        - Processing method: [how to process]
        - Validation: [how to verify]
        - Output format: [how to present]

        OPTIMIZATION:
        - Efficiency notes: [performance considerations]
        - Alternative approaches: [other methods]
        - Quality assurance: [verification steps]
        """

        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                messages=[{"role": "user", "content": analysis_prompt}]
            )
            analysis = message.content[0].text

            # Convert analysis to JSON structure
            json_structure = self._create_json_structure(query, analysis)
            return json_structure

        except Exception as e:
            return {
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "query": query
            }

    def _create_json_structure(self, query: str, analysis: str) -> Dict[str, Any]:
        """Convert analysis text to structured JSON"""

        # Parse the analysis sections
        parsed_sections = self._parse_analysis_text(analysis)

        # Create structured JSON
        json_structure = {
            "metadata": {
                "query": query,
                "timestamp": datetime.now().isoformat(),
                "model_used": "claude-sonnet-4-20250514",
                "analysis_version": "1.0"
            },
            "chain_of_thought": {
                "query_analysis": {
                    "query_type": parsed_sections.get("query_type", "unknown"),
                    "complexity_level": parsed_sections.get("complexity_level", "medium"),
                    "information_needed": parsed_sections.get("information_needed", []),
                    "tools_required": parsed_sections.get("tools_required", []),
                    "approach_rationale": parsed_sections.get("approach_rationale", "")
                },
                "execution_steps": self._extract_execution_steps(parsed_sections.get("execution_strategy", "")),
                "information_processing": {
                    "data_extraction": parsed_sections.get("data_extraction", []),
                    "processing_method": parsed_sections.get("processing_method", ""),
                    "validation_steps": parsed_sections.get("validation", []),
                    "output_format": parsed_sections.get("output_format", "")
                },
                "optimization": {
                    "efficiency_notes": parsed_sections.get("efficiency_notes", []),
                    "alternative_approaches": parsed_sections.get("alternative_approaches", []),
                    "quality_assurance": parsed_sections.get("quality_assurance", [])
                }
            },
            "execution_summary": {
                "total_steps": len(self._extract_execution_steps(parsed_sections.get("execution_strategy", ""))),
                "estimated_complexity": self._estimate_complexity(parsed_sections),
                "primary_tools": self._identify_primary_tools(parsed_sections),
                "success_factors": self._identify_success_factors(parsed_sections)
            }
        }

        return json_structure

    def _parse_analysis_text(self, analysis: str) -> Dict[str, Any]:
        """Parse analysis text into key-value pairs"""
        parsed = {}

        # Define patterns for different information types
        patterns = {
            "query_type": r"Query type:\s*(.+?)(?:\n|$)",
            "complexity_level": r"Complexity level:\s*(.+?)(?:\n|$)",
            "information_needed": r"Information needed:\s*(.+?)(?:\n|$)",
            "tools_required": r"Tools required:\s*(.+?)(?:\n|$)",
            "ambiguity_type": r"Ambiguity reason:\s*(.+?)(?:\n|$)",

            "approach_rationale": r"Approach rationale:\s*(.+?)(?:\n|$)",
            "data_extraction": r"Data extraction:\s*(.+?)(?:\n|$)",
            "processing_method": r"Processing method:\s*(.+?)(?:\n|$)",
            "validation": r"Validation:\s*(.+?)(?:\n|$)",
            "output_format": r"Output format:\s*(.+?)(?:\n|$)",
            "efficiency_notes": r"Efficiency notes:\s*(.+?)(?:\n|$)",
            "alternative_approaches": r"Alternative approaches:\s*(.+?)(?:\n|$)",
            "quality_assurance": r"Quality assurance:\s*(.+?)(?:\n|$)"
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, analysis, re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                # Convert comma-separated values to lists where appropriate
                if key in ["information_needed", "tools_required", "data_extraction", "validation", "efficiency_notes",
                           "alternative_approaches", "quality_assurance", "ambiguity_type"]:
                    parsed[key] = [item.strip() for item in value.split(',') if item.strip()]
                else:
                    parsed[key] = value

        # Extract execution strategy separately
        strategy_match = re.search(r"EXECUTION_STRATEGY:(.*?)(?=INFORMATION_PROCESSING|OPTIMIZATION|$)", analysis,
                                   re.DOTALL)
        if strategy_match:
            parsed["execution_strategy"] = strategy_match.group(1).strip()

        return parsed

    def _extract_execution_steps(self, execution_text: str) -> List[Dict[str, Any]]:
        """Extract structured execution steps"""
        steps = []

        # Look for Step patterns
        step_pattern = r"Step (\d+):\s*(.+?)\s*-\s*Reasoning:\s*(.+?)(?=Step \d+:|$)"
        matches = re.findall(step_pattern, execution_text, re.DOTALL)

        for step_num, action, reasoning in matches:
            steps.append({
                "step_number": int(step_num),
                "action": action.strip(),
                "reasoning": reasoning.strip(),
                "estimated_cost": self._estimate_step_cost(action),
                "dependencies": [],  # Could be enhanced to detect dependencies
                "output_type": self._classify_output_type(action)
            })

        return steps

    def _estimate_step_cost(self, action: str) -> str:
        """Estimate computational cost of a step"""
        action_lower = action.lower()
        if any(word in action_lower for word in ['search', 'fetch', 'web']):
            return "high"
        elif any(word in action_lower for word in ['calculate', 'compute', 'analyze']):
            return "medium"
        else:
            return "low"

    def _classify_output_type(self, action: str) -> str:
        """Classify the type of output expected from this step"""
        action_lower = action.lower()
        if 'search' in action_lower:
            return "search_results"
        elif any(word in action_lower for word in ['calculate', 'compute']):
            return "calculation"
        elif 'extract' in action_lower:
            return "extracted_data"
        elif any(word in action_lower for word in ['structure', 'format', 'organize']):
            return "formatted_output"
        else:
            return "processed_information"

    def _estimate_complexity(self, parsed_sections: Dict[str, Any]) -> str:
        """Estimate overall complexity based on parsed information"""
        complexity_indicators = 0

        if isinstance(parsed_sections.get("tools_required"), list):
            complexity_indicators += len(parsed_sections["tools_required"])

        if "execution_strategy" in parsed_sections:
            step_count = len(re.findall(r"Step \d+:", parsed_sections["execution_strategy"]))
            complexity_indicators += step_count

        if complexity_indicators <= 2:
            return "low"
        elif complexity_indicators <= 5:
            return "medium"
        else:
            return "high"

    def _identify_primary_tools(self, parsed_sections: Dict[str, Any]) -> List[str]:
        """Identify the primary tools needed"""
        tools = parsed_sections.get("tools_required", [])
        if isinstance(tools, str):
            return [tool.strip() for tool in tools.split(',')]
        return tools if isinstance(tools, list) else []

    def _identify_success_factors(self, parsed_sections: Dict[str, Any]) -> List[str]:
        """Identify key factors for successful execution"""
        factors = []

        # Look for quality assurance items
        qa_items = parsed_sections.get("quality_assurance", [])
        if isinstance(qa_items, list):
            factors.extend(qa_items)

        # Add efficiency considerations
        efficiency = parsed_sections.get("efficiency_notes", [])
        if isinstance(efficiency, list):
            factors.extend([f"Efficiency: {item}" for item in efficiency])

        return factors


class JSONCOTProcessor:
    """Helper class to process and manipulate JSON COT structures"""

    @staticmethod
    def to_tree_view(json_cot: Dict[str, Any]) -> str:
        """Convert JSON structure back to tree view for display"""
        tree_lines = []
        tree_lines.append(f'Query: "{json_cot["metadata"]["query"]}"')
        tree_lines.append("│")

        cot = json_cot["chain_of_thought"]

        # Query Analysis
        tree_lines.append("├── STEP 1: QUERY ANALYSIS")
        qa = cot["query_analysis"]
        tree_lines.append(f"│   ├── Query Type: {qa['query_type']}")
        tree_lines.append(f"│   ├── Complexity: {qa['complexity_level']}")
        tree_lines.append(f"│   └── Tools Required: {', '.join(qa['tools_required'])}")
        tree_lines.append("│")

        # Execution Steps
        tree_lines.append("├── STEP 2: EXECUTION STRATEGY")
        for step in cot["execution_steps"]:
            tree_lines.append(f"│   ├── Step {step['step_number']}: {step['action']}")
            tree_lines.append(f"│   │   └── Reasoning: {step['reasoning']}")
        tree_lines.append("│")

        # Information Processing
        tree_lines.append("├── STEP 3: INFORMATION PROCESSING")
        ip = cot["information_processing"]
        if ip["data_extraction"]:
            tree_lines.append(f"│   ├── Extract: {', '.join(ip['data_extraction'])}")
        if ip["processing_method"]:
            tree_lines.append(f"│   ├── Process: {ip['processing_method']}")
        tree_lines.append(f"│   └── Output: {ip['output_format']}")
        tree_lines.append("│")

        # Summary
        summary = json_cot["execution_summary"]
        tree_lines.append(f"└── EXECUTION SUMMARY")
        tree_lines.append(f"    ├── Total Steps: {summary['total_steps']}")
        tree_lines.append(f"    ├── Complexity: {summary['estimated_complexity']}")
        tree_lines.append(f"    └── Primary Tools: {', '.join(summary['primary_tools'])}")

        return "\n".join(tree_lines)

    @staticmethod
    def extract_execution_plan(json_cot: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract just the execution steps for processing"""
        return json_cot["chain_of_thought"]["execution_steps"]

    @staticmethod
    def get_complexity_metrics(json_cot: Dict[str, Any]) -> Dict[str, Any]:
        """Get complexity analysis metrics"""
        return {
            "total_steps": json_cot["execution_summary"]["total_steps"],
            "complexity_level": json_cot["execution_summary"]["estimated_complexity"],
            "tools_count": len(json_cot["execution_summary"]["primary_tools"]),
            "high_cost_steps": len([
                step for step in json_cot["chain_of_thought"]["execution_steps"]
                if step["estimated_cost"] == "high"
            ])
        }


# Usage functions
def generate_json_cot_for_query(query: str, api_key: str) -> Dict[str, Any]:
    """Generate JSON chain of thought for any query"""
    generator = JSONChainOfThoughtGenerator(api_key)
    return generator.generate_json_cot(query)


def demo_json_cot():
    """Demonstrate JSON chain of thought generation"""

    API_KEY = ""  # Replace with actual key

    test_queries = [

        "who can drive car from San Diego to Mexico city?"
    ]

    generator = JSONChainOfThoughtGenerator(API_KEY)
    processor = JSONCOTProcessor()

    for query in test_queries:
        print("=" * 80)
        print(f"JSON CHAIN OF THOUGHT ANALYSIS")
        print("=" * 80)

        try:
            # Generate JSON structure
            json_result = generator.generate_json_cot(query)

            # Pretty print JSON
            print("JSON STRUCTURE:")
            print("-" * 40)
            print(json.dumps(json_result, indent=2))

            print("\n" + "=" * 40)
            print("TREE VIEW:")
            print("-" * 40)
            tree_view = processor.to_tree_view(json_result)
            print(tree_view)

            print("\n" + "=" * 40)
            print("COMPLEXITY METRICS:")
            print("-" * 40)
            metrics = processor.get_complexity_metrics(json_result)
            for key, value in metrics.items():
                print(f"{key}: {value}")

        except Exception as e:
            print(f"Error: {e}")

        input("\nPress Enter for next query...")


if __name__ == "__main__":
    demo_json_cot()