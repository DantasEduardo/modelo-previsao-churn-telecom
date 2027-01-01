from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Mapping

import boto3
from botocore.exceptions import ClientError, WaiterError

logger = logging.getLogger(__name__)


class CloudFormationDeployer:
    """Deploy CloudFormation templates and wait for stack completion.

    The class uses change sets for both creation and updates. A change set lets
    CloudFormation calculate the proposed changes before they are executed.
    It does not create or manage IAM roles on behalf of the caller.
    """

    def __init__(
        self,
        session: boto3.Session,
        waiter_delay: int = 5,
        waiter_max_attempts: int = 120,
    ) -> None:
        self.client = session.client("cloudformation")
        self.waiter_config = {
            "Delay": waiter_delay,
            "MaxAttempts": waiter_max_attempts,
        }

    @staticmethod
    def read_template(template_path: Path) -> str:
        path = Path(template_path)
        if not path.is_file():
            raise FileNotFoundError(f"CloudFormation template not found: {path}")
        return path.read_text(encoding="utf-8")

    def deploy_template(
        self,
        *,
        stack_name: str,
        template_body: str,
        parameters: Mapping[str, str] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Create or update a stack and return its CloudFormation outputs."""
        if not stack_name.strip():
            raise ValueError("stack_name cannot be empty")
        if not template_body.strip():
            raise ValueError("template_body cannot be empty")

        self.client.validate_template(TemplateBody=template_body)
        stack_exists = self._stack_exists(stack_name)
        change_set_type = "UPDATE" if stack_exists else "CREATE"
        change_set_name = f"{stack_name}-{uuid.uuid4().hex[:10]}"

        request: dict[str, Any] = {
            "StackName": stack_name,
            "ChangeSetName": change_set_name,
            "ChangeSetType": change_set_type,
            "TemplateBody": template_body,
            "Description": f"Deployment of {stack_name}",
        }

        if parameters:
            request["Parameters"] = [
                {"ParameterKey": key, "ParameterValue": value}
                for key, value in parameters.items()
            ]
        if tags:
            request["Tags"] = [
                {"Key": key, "Value": value}
                for key, value in tags.items()
            ]

        logger.info(
            "Creating %s change set for stack '%s'",
            change_set_type,
            stack_name,
        )
        self.client.create_change_set(**request)

        try:
            self.client.get_waiter("change_set_create_complete").wait(
                ChangeSetName=change_set_name,
                StackName=stack_name,
                WaiterConfig=self.waiter_config,
            )
        except WaiterError as error:
            change_set = self.client.describe_change_set(
                ChangeSetName=change_set_name,
                StackName=stack_name,
            )
            reason = change_set.get("StatusReason", str(error))
            status = change_set.get("Status")

            if status == "FAILED" and self._is_no_changes_message(reason):
                logger.info("Stack '%s' is already up to date", stack_name)
                self._delete_change_set(change_set_name, stack_name)
                return self._get_outputs(stack_name)

            self._delete_change_set(change_set_name, stack_name)
            raise RuntimeError(
                f"Could not create change set for '{stack_name}': {reason}"
            ) from error

        change_set = self.client.describe_change_set(
            ChangeSetName=change_set_name,
            StackName=stack_name,
        )
        changes = change_set.get("Changes", [])
        if not changes:
            logger.info("No changes detected for stack '%s'", stack_name)
            self._delete_change_set(change_set_name, stack_name)
            return self._get_outputs(stack_name)

        logger.info(
            "Executing change set '%s' for stack '%s' (%s)",
            change_set_name,
            stack_name,
            change_set_type,
        )
        self.client.execute_change_set(
            ChangeSetName=change_set_name,
            StackName=stack_name,
        )

        waiter_name = (
            "stack_create_complete"
            if change_set_type == "CREATE"
            else "stack_update_complete"
        )
        try:
            self.client.get_waiter(waiter_name).wait(
                StackName=stack_name,
                WaiterConfig=self.waiter_config,
            )
        except WaiterError as error:
            failure_detail = self._get_stack_failure_detail(stack_name)
            raise RuntimeError(
                f"CloudFormation deployment failed for '{stack_name}'. "
                f"{failure_detail}"
            ) from error
        finally:
            self._delete_change_set(change_set_name, stack_name)

        logger.info("Stack '%s' deployment completed", stack_name)
        return self._get_outputs(stack_name)

    def deploy_file(
        self,
        *,
        stack_name: str,
        template_path: Path,
        parameters: Mapping[str, str] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        return self.deploy_template(
            stack_name=stack_name,
            template_body=self.read_template(template_path),
            parameters=parameters,
            tags=tags,
        )

    def _stack_exists(self, stack_name: str) -> bool:
        try:
            self.client.describe_stacks(StackName=stack_name)
            return True
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            message = error.response.get("Error", {}).get("Message", "")
            if code == "ValidationError" and "does not exist" in message.lower():
                return False
            raise

    @staticmethod
    def _is_no_changes_message(message: str) -> bool:
        normalized = message.lower()
        return (
            "didn't contain changes" in normalized
            or "no updates are to be performed" in normalized
            or "no changes" in normalized
        )

    def _get_outputs(self, stack_name: str) -> dict[str, str]:
        response = self.client.describe_stacks(StackName=stack_name)
        stacks = response.get("Stacks", [])
        if not stacks:
            return {}
        return {
            item["OutputKey"]: item["OutputValue"]
            for item in stacks[0].get("Outputs", [])
            if "OutputKey" in item and "OutputValue" in item
        }

    def _get_stack_failure_detail(self, stack_name: str) -> str:
        details: list[str] = []
        try:
            stacks = self.client.describe_stacks(StackName=stack_name).get(
                "Stacks", []
            )
            if stacks:
                stack = stacks[0]
                details.append(
                    f"Status={stack.get('StackStatus')}; "
                    f"Reason={stack.get('StackStatusReason', 'not provided')}"
                )

            events = self.client.describe_stack_events(
                StackName=stack_name
            ).get("StackEvents", [])
            failed_events = [
                event
                for event in events
                if event.get("ResourceStatus", "").endswith("_FAILED")
            ]
            if failed_events:
                event = failed_events[0]
                details.append(
                    "Latest failed resource: "
                    f"{event.get('LogicalResourceId')} - "
                    f"{event.get('ResourceStatusReason', 'reason not provided')}"
                )
        except ClientError as error:
            details.append(f"Could not retrieve stack diagnostics: {error}")

        return " | ".join(details) if details else "No additional details available."

    def _delete_change_set(self, change_set_name: str, stack_name: str) -> None:
        try:
            self.client.delete_change_set(
                ChangeSetName=change_set_name,
                StackName=stack_name,
            )
        except ClientError:
            logger.debug(
                "Could not delete change set '%s'; it may already be unavailable",
                change_set_name,
                exc_info=True,
            )
