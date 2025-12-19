# backend/pull_requests/services.py
import requests
import openai
import json
import re
import logging
import hashlib
from django.conf import settings
from django.core.cache import cache
from .models import PullRequest
from repository.models import BitbucketWorkspace
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

# Get a logger instance for this module
logger = logging.getLogger(__name__)

def get_bitbucket_access_token(workspace_slug: str):
    """
    Fetches a Bitbucket access token, using a cache and refresh tokens.
    """
    CACHE_KEY = f'bitbucket_access_token_{workspace_slug}'
    
    # 1. First, try to get the access token from the cache
    token = cache.get(CACHE_KEY)
    if token:
        logger.info("Found Bitbucket access token in cache.")
        return token

    # 2. If not in cache, try to use a refresh token from the database
    logger.info("Access token not in cache. Attempting to use refresh token.")
    workspace, _ = BitbucketWorkspace.objects.get_or_create(workspace_slug=workspace_slug)
    refresh_token = workspace.refresh_token
    
    token_url = 'https://bitbucket.org/site/oauth2/access_token'
    client_id = settings.BITBUCKET_OAUTH_KEY
    client_secret = settings.BITBUCKET_OAUTH_SECRET
    auth = requests.auth.HTTPBasicAuth(client_id, client_secret)

    if refresh_token:
        try:
            logger.info(f"Found refresh token for workspace '{workspace_slug}'. Attempting refresh.")
            data = {'grant_type': 'refresh_token', 'refresh_token': refresh_token}
            response = requests.post(token_url, data=data, auth=auth)
            response.raise_for_status()
            
            token_data = response.json()
            access_token = token_data['access_token']
            
            # Update the refresh token in the database (it might have changed)
            workspace.refresh_token = token_data['refresh_token']
            workspace.save()
            
            # Cache the new access token
            expires_in = token_data.get('expires_in', 3600) - 300
            cache.set(CACHE_KEY, access_token, timeout=expires_in)
            
            logger.info("Successfully refreshed access token.")
            return access_token
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to refresh token: {e}. Will attempt a new grant.") 
            # If refresh fails, fall through to the client credentials grant

    # 3. If no refresh token or refresh failed, perform the initial grant
    logger.info("Performing initial client credentials grant.")
    try:
        data = {'grant_type': 'client_credentials'}
        response = requests.post(token_url, data=data, auth=auth)
        response.raise_for_status()

        token_data = response.json()
        access_token = token_data['access_token']

        # Save the new refresh token for the first time
        workspace.refresh_token = token_data['refresh_token']
        workspace.save()
        
        # Cache the new access token
        expires_in = token_data.get('expires_in', 3600) - 300
        cache.set(CACHE_KEY, access_token, timeout=expires_in)
        
        logger.info("Successfully obtained new access and refresh tokens.")
        return access_token
    except requests.exceptions.RequestException as e:
        logger.error(f"Error getting Bitbucket access token: {e}")
        return None


def get_pr_diff_from_bitbucket(pull_request: PullRequest) -> str:
    """
    Fetches the raw diff for a specific pull request from the Bitbucket API.
    """
    repo = pull_request.repository
    access_token = get_bitbucket_access_token(workspace_slug=repo.workspace_slug)
    
    if not access_token:
        raise Exception("Could not retrieve Bitbucket access token.")

    api_url = (
        f"https://api.bitbucket.org/2.0/repositories/{repo.workspace_slug}/{repo.slug}/"
        f"pullrequests/{pull_request.bitbucket_id}/diff"
    )
    
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "text/plain"
    }
    
    response = requests.get(api_url, headers=headers)
    response.raise_for_status()
    
    return response.text

def call_llm_api(prompt: str, agent_name: str) -> dict:
    """Makes the actual call to the OpenAI API."""
    api_key = settings.OPENAI_API_KEY
    if not api_key:
        raise Exception("OPENAI_API_KEY is not configured in settings.")
        
    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4.1",  # Or your preferred model
            messages=[
                {"role": "system", "content": f"You are a specialized code analysis agent named {agent_name}."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        logger.error(f"Error during {agent_name} analysis: {e}")
        return {"error": str(e)}

# --- Migrated AI Agent Framework from pre_commit.py ---

class BaseAgent(ABC):
    """Abstract base class for all analysis agents, adapted for Django."""
    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    @abstractmethod
    def get_prompt_template(self) -> str:
        """Return the prompt template for this agent"""
        pass

    def analyze(self, diff_text: str) -> dict:
        """Analyzes the diff data and returns structured results."""
        prompt = self.get_prompt_template().format(diff=diff_text)
        return call_llm_api(prompt, self.agent_name)

class CredentialDetectionAgent(BaseAgent):
    """Agent specialized in detecting hardcoded credentials in code changes"""
    def __init__(self):
        super().__init__("CredentialDetection")
    
    def get_prompt_template(self) -> str:
        return """
        You are a credential detection agent. Your ONLY job is to find hardcoded secrets in any programming language.

        **Your focus is on universal secret patterns:**
        - API keys, OAuth tokens (e.g., `sk_live_...`, `ghp_...`).
        - Passwords in connection strings (e.g., `postgres://user:password@host`).
        - High-entropy strings assigned to variables named `SECRET_KEY`, `API_TOKEN`, `PASSWORD`, etc.
        - Default credentials (e.g., `user: 'admin'`, `password: 'guest'`).
        - Private keys (e.g., `-----BEGIN RSA PRIVATE KEY-----`).

        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "found_credentials": true or false,
            "credential_count": number,
            "severity": "HIGH",
            "detected_credentials": [
                {{
                    "type": "api_key",
                    "file_name": "path/to/file.py",
                    "function_name": "relevant_function_name",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "potential_impact": "Brief description of the potential security impact if this secret is compromised.",
                    "recommendation": "Provide a specific recommendation, e.g., 'Do not hardcode API keys. Use environment variables or a secrets manager.'"
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class APIChangeAgent(BaseAgent):
    """Agent specialized in detecting API changes and new endpoint calls"""
    def __init__(self):
        super().__init__("APIChange")
    
    def get_prompt_template(self) -> str:
        return """
        You are an API change detection agent. Analyze the git diff and identify changes **strictly related to API contracts and external service calls**.

        **Your focus is on:**
        - New or removed API endpoints (e.g., in `urls.py` or a framework's router).
        - Changes to request/response fields in existing endpoints.
        - New calls to external third-party APIs (e.g., using `requests`, `httpx`).

        **Do NOT report on internal business logic changes.**
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "api_changes_found": true or false,
            "change_count": number,
            "severity": "MEDIUM",
            "detected_changes": [
                {{
                    "type": "new_endpoint",
                    "file_name": "path/to/file.py",
                    "function_name": "relevant_function_name",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "recommendation": "Provide a specific recommendation (e.g., 'Ensure the new endpoint is properly authenticated and authorized').",
                    "potential_impact": "Description of potential impact"
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class BusinessLogicAgent(BaseAgent):
    """Agent specialized in detecting business logic changes"""
    def __init__(self):
        super().__init__("BusinessLogic")
    
    def get_prompt_template(self) -> str:
        return """
        You are a business logic analysis agent. Analyze the git diff and identify significant changes to **internal algorithms, financial calculations, or core business rules**.

        **Your focus is on:**
        - Changes to pricing, discounts, or other financial logic.
        - Modifications to user permission checks or authorization rules.
        - Alterations in data processing algorithms that are not API-related.
        
        **Do NOT report on simple API endpoint additions.**
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "logic_changes_found": true or false,
            "change_count": number,
            "severity": "MEDIUM",
            "detected_changes": [
                {{
                    "type": "algorithm_change",
                    "file_name": "path/to/file.py",
                    "function_name": "relevant_function_name",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "potential_impact": "SPECIFIC business impact based on the actual change",
                    "recommendation": "Provide a specific recommendation (e.g., 'Verify the new discount logic with the finance team')."
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class DataSchemaAgent(BaseAgent):
    """Agent specialized in detecting database schema and data model changes"""
    def __init__(self):
        super().__init__("DataSchema")
    
    def get_prompt_template(self) -> str:
        return """
        You are a data schema analysis agent. Analyze the git diff and identify changes **strictly related to database models, schemas, or data structures.**

        **Your focus is on:**
        - Adding, removing, or modifying fields in a database model (e.g., in a Django models.py file).
        - Changes to data types, constraints (e.g., `null=True`), or default values.
        - Raw SQL migration files that alter table structures.

        **Do NOT report on how the data in these models is used.**
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "schema_changes_found": true or false,
            "change_count": number,
            "severity": "HIGH",
            "detected_changes": [
                {{
                    "type": "field_addition",
                    "file_name": "path/to/models.py",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "potential_impact": "SPECIFIC data impact based on the actual change",
                    "recommendation": "Provide a specific recommendation (e.g., 'Ensure a data migration plan is in place for existing records')."
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class MaliciousCodeAgent(BaseAgent):
    """Agent specialized in detecting potentially malicious code and security vulnerabilities"""
    def __init__(self):
        super().__init__("MaliciousCode")
    
    def get_prompt_template(self) -> str:
        return """
        You are a malicious code detection agent. Your focus is on severe vulnerabilities like **SQL Injection, Command Injection, XSS, SSRF, and insecure deserialization**.

        **IMPORTANT: Do NOT report on the following, as they are handled by other agents:**
        - Hardcoded credentials, API keys, or secrets.
        - Weak cryptography (like SHA1 or MD5).
        - General secure coding practices.

        Analyze the git diff and identify potential security vulnerabilities based on your specific focus.
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "malicious_code_found": true or false,
            "threat_count": number,
            "severity": "HIGH",
            "detected_threats": [
                {{
                    "type": "injection",
                    "file_name": "path/to/file.py",
                    "function_name": "relevant_function_name",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "potential_impact": "SPECIFIC security impact",
                    "remediation": "SPECIFIC recommendation to fix this issue"
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class SecureDefaultsAgent(BaseAgent):
    """Agent specialized in detecting secure coding defaults and best practices"""
    def __init__(self):
        super().__init__("SecureDefaults")
    
    def get_prompt_template(self) -> str:
        return """
        **CRITICAL INSTRUCTION: Your ONLY job is to find application misconfigurations. You are STRICTLY FORBIDDEN from reporting on secrets, credentials, API keys, or passwords. Reporting a secret is a failure of your task and will be rejected.**

        You are a secure defaults detection agent.
        
        **If you see a hardcoded secret, you MUST ignore it. That is the responsibility of another agent.**

        **Your focus is ONLY on universal misconfigurations like:**
        - Running an application in `DEBUG` or development mode.
        - Overly permissive CORS policies.
        - Missing common security headers.
        - Use of outdated or weak cryptographic algorithms (e.g., `MD5`, `SHA1`).

        **Do NOT report on vulnerabilities like SQL Injection or XSS.**
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "secure_defaults_followed": false,
            "severity": "MEDIUM",
            "detected_issues": [
                {{
                    "type": "insecure_method",
                    "file_name": "path/to/file.py",
                    "function_name": "relevant_function_name",
                    "line_number": "approximate_line_number",
                    "snippet": "single line of code with the issue",
                    "highlighted_snippet": "Larger 5-7 line code block for context.",
                    "highlight_line": "The line number within the highlighted_snippet to draw attention to.",
                    "potential_impact": "Brief description of the potential security impact of the misconfiguration.",
                    "recommendation": "SPECIFIC recommendation to fix this exact issue"
                }}
            ],
            "explanation": "Brief explanation"
        }}
        """

class ChangeTypeDetectionAgent(BaseAgent):
    """Agent specialized in detecting the type of change based on broad categories"""
    def __init__(self):
        super().__init__("ChangeTypeDetection")
    
    def get_prompt_template(self) -> str:
        # This prompt is extracted directly from your pre_commit.py file
        return """
        You are a change type detection agent. Classify the code changes into one of these broad categories:
        1. Functional Enhancements
        2. UI/UX Improvements
        3. Performance Optimization
        4. Security & Compliance
        5. Maintenance & Bug Fixes
        Below is the git diff to analyze:
        ```
        {diff}
        ```
        Respond with ONLY a JSON object:
        {{
            "change_type": "Primary category from the 5 categories above",
            "confidence": "confidence score from 0-1",
            "reasoning": "Detailed explanation of why this category was chosen"
        }}
        """

# def deduplicate_and_prioritize_findings(all_findings: list) -> list:
#     """
#     Deduplicates a list of findings from multiple agents based on the hash
#     of the code snippet. If a duplicate is found, it prioritizes the finding
#     from the more specialized agent.

#     Args:
#         all_findings: A list of finding dictionaries. Each dict is expected
#                       to have 'file_name', 'snippet', and 'source_agent'.

#     Returns:
#         A list of unique, prioritized finding dictionaries.
#     """
#     # The more specific an agent is, the higher its priority should be.
#     AGENT_PRIORITY = {
#         "CredentialDetection": 1,
#         "MaliciousCode": 2,
#         "SecureDefaults": 3,
#         "DataSchema": 4,
#         "APIChange": 5,
#         "BusinessLogic": 6,
#     }
#     DEFAULT_PRIORITY = 99

#     unique_findings = {}

#     # Sort findings by priority to process the most important ones first
#     all_findings.sort(key=lambda f: AGENT_PRIORITY.get(f.get('source_agent'), DEFAULT_PRIORITY))

#     for finding in all_findings:
#         try:
#             file_name = finding.get("file_name")
#             snippet = finding.get("snippet")

#             # Skip if the essential fields for hashing are missing
#             if not file_name or not snippet:
#                 continue

#             # Normalize the snippet by removing all whitespace to create a consistent hash
#             # This makes the check insensitive to minor formatting differences
#             normalized_snippet = "".join(str(snippet).split())
            
#             # Create a unique hash based on the file and the content of the code snippet
#             finding_hash = hashlib.md5(f"{file_name}:{normalized_snippet}".encode()).hexdigest()

#             # If a finding with this exact code hasn't been seen, add it.
#             # Because the list is sorted by priority, the first one we see is the one we keep.
#             if finding_hash not in unique_findings:
#                 unique_findings[finding_hash] = finding

#         except Exception as e:
#             logger.warning(f"Could not process finding due to an unexpected error: {finding}. Error: {e}")
#             continue

#     return list(unique_findings.values())
def deduplicate_and_prioritize_findings(all_findings: list) -> list:
    """
    Deduplicate findings but keep distinct issues from different agents.
    If multiple findings from the same agent point to the same snippet,
    keep only the highest-severity one (HIGH > MEDIUM > LOW).
    Always preserve severity and other important fields.
    """
    logger.info("Deduplication: Received %d findings", len(all_findings))
    AGENT_PRIORITY = {
        "CredentialDetection": 1,
        "MaliciousCode": 2,
        "SecureDefaults": 3,
        "DataSchema": 4,
        "APIChange": 5,
        "BusinessLogic": 6,
    }
    DEFAULT_PRIORITY = 99

    SEVERITY_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}

    unique_findings = {}

    # Sort so higher-priority agents are processed first
    all_findings.sort(key=lambda f: AGENT_PRIORITY.get(f.get("source_agent"), DEFAULT_PRIORITY))
    logger.info("=== Raw findings before deduplication ===")
    for idx, f in enumerate(all_findings, start=1):
        logger.info(
            "Finding #%d | agent=%s | file=%s | type=%s | severity=%s | snippet=%s",
            idx,
            f.get("source_agent"),
            f.get("file_name"),
            f.get("type"),
            f.get("severity"),
            (f.get("snippet") or "")[:80],  # trim long snippet
        )
    logger.info("=== End raw findings ===")

    for finding in all_findings:
        try:
            file_name = finding.get("file_name")
            snippet = finding.get("snippet")
            agent = finding.get("source_agent")
            issue_type = finding.get("type", "N/A")

            if not file_name or not snippet or not agent:
                continue

            normalized_snippet = "".join(str(snippet).split())

            # Hash ensures uniqueness across file + snippet + agent + issue_type
            finding_hash = hashlib.md5(
                f"{file_name}:{normalized_snippet}:{agent}:{issue_type}".encode()
            ).hexdigest()

            # Always ensure severity exists
            normalized_finding = dict(finding)  # shallow copy
            normalized_finding["severity"] = finding.get("severity", "LOW")

            if finding_hash not in unique_findings:
                unique_findings[finding_hash] = normalized_finding
            else:
                # If a duplicate exists, keep the one with higher severity
                existing = unique_findings[finding_hash]
                existing_rank = SEVERITY_RANK.get(existing.get("severity", "LOW"), 1)
                new_rank = SEVERITY_RANK.get(normalized_finding.get("severity", "LOW"), 1)

                if new_rank > existing_rank:
                    logger.info(
                        "Deduplication: Replacing existing finding with higher severity. "
                        "agent=%s, file=%s, type=%s, snippet=%s",
                        agent, file_name, issue_type, snippet,
                    )
                    unique_findings[finding_hash] = normalized_finding
                else:
                    logger.info(
                        "Deduplication: Dropping duplicate finding. "
                        "agent=%s, file=%s, type=%s, snippet=%s",
                        agent, file_name, issue_type, snippet,
                    )

        except Exception as e:
            logger.warning("Could not process finding due to error: %s. Error: %s", finding, e)
            continue

    return list(unique_findings.values())


def enforce_agent_responsibilities(findings: list) -> list:
    """
    A programmatic safety net to clean up any findings where an agent
    overstepped its responsibilities.
    """
    cleaned_findings = []
    # Define keywords that are the exclusive domain of CredentialDetectionAgent
    credential_keywords = ['secret', 'credential', 'password', 'key', 'token']

    for finding in findings:
        source_agent = finding.get('source_agent')
        finding_type = finding.get('type', '').lower()

        # Rule 1: SecureDefaultsAgent should NEVER report on credentials.
        if source_agent == 'SecureDefaults':
            if any(keyword in finding_type for keyword in credential_keywords):
                logger.info(f"INFO: Discarding incorrect credential finding from SecureDefaults: {finding_type}")
                continue
        

        # Rule 2: MaliciousCodeAgent should also NEVER report on credentials.
        if source_agent == 'MaliciousCode':
            if any(keyword in finding_type for keyword in credential_keywords):
                logger.info(f"INFO: Discarding incorrect credential finding from MaliciousCode: {finding_type}")
                continue
        
        cleaned_findings.append(finding)
        
    return cleaned_findings

def run_all_analyses(diff_text: str) -> dict:
    """
    Orchestrates the analysis of a diff by running it through multiple AI agents,
    then deduplicates and prioritizes the results.

    Args:
        diff_text: The raw git diff string to analyze.

    Returns:
        A dictionary containing the deduplicated findings and other analysis results.
    """
    # 1. Define agents that find line-specific issues (for deduplication)
    # We map the agent object to the key where its findings are stored in the JSON response.
    line_based_agents = {
        CredentialDetectionAgent(): "detected_credentials",
        MaliciousCodeAgent(): "detected_threats",
        SecureDefaultsAgent(): "detected_issues",
        DataSchemaAgent(): "detected_changes",
        APIChangeAgent(): "detected_changes",
        BusinessLogicAgent(): "detected_changes",
    }
    
    # Agents that provide summary analysis (not for deduplication)
    change_type_agent = ChangeTypeDetectionAgent()

    all_findings = []
    
    agents_to_run = list(line_based_agents.keys())
    
    # Use ThreadPoolExecutor to run all agent.analyze calls concurrently.
    # `max_workers` limits how many API calls you make at once. 5 is a safe start.
    logger.info(f"Running {len(agents_to_run)} agents in parallel...")
    with ThreadPoolExecutor(max_workers=5) as executor:
        # executor.map runs the lambda function for each agent in the list.
        # It returns an iterator of results in the same order as the agents_to_run list.
        results = executor.map(lambda agent: agent.analyze(diff_text), agents_to_run)

    # 2. Process the results collected from the parallel execution
    for agent, result in zip(agents_to_run, results):
        try:
            # Get the key (e.g., "detected_credentials") associated with this agent
            findings_key = line_based_agents[agent]
            findings = result.get(findings_key, [])

            if findings:
                # Propagate top-level severity into each finding (if not already set)
                severity_from_agent = result.get("severity")
                for finding in findings:
                    finding['source_agent'] = agent.agent_name
                    if not finding.get("severity") and severity_from_agent:
                        finding["severity"] = severity_from_agent
                all_findings.extend(findings)
        except Exception as e:
            # This ensures that if one agent's result is malformed, the whole process doesn't crash
            logger.error(f"Error processing result for agent {agent.agent_name}: {e}")

    # 3. Enforce agent responsibilities immediately after collecting all findings.
    # This ensures that invalid findings are removed before deduplication.
    all_findings = enforce_agent_responsibilities(all_findings)
    
    # 4. Run summary agents separately
    try:
        change_type_result = change_type_agent.analyze(diff_text)
    except Exception as e:
        logger.error(f"Error running agent {change_type_agent.agent_name}: {e}")
        change_type_result = {"error": str(e)}

    # 5. Deduplicate and prioritize the cleaned list of findings
    final_findings = deduplicate_and_prioritize_findings(all_findings)
    
    # 6. Compile the final structured result
    return {
        "analysis_summary": change_type_result,
        "detailed_findings": final_findings,
        "stats": {
            "raw_finding_count": len(all_findings),
            "unique_finding_count": len(final_findings),
        }
    }
