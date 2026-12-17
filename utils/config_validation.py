"""Validation utilities for configuration parameters."""

import math
from numbers import Real


def validate_api_endpoint(api_endpoint: str) -> None:
    """
    Validate that the API endpoint is not a placeholder.
    
    Args:
        api_endpoint: The API endpoint to validate
        
    Raises:
        ValueError: If the API endpoint is still set to a placeholder value
    """
    if api_endpoint and "<YOUR_API_ENDPOINT>" in api_endpoint:
        raise ValueError(
            "Error: api_endpoint is still set to the placeholder '<YOUR_API_ENDPOINT>'. "
            "Please replace it with your actual API endpoint in the configuration file."
        )


def validate_api_key(api_key: str) -> None:
    """
    Validate that the API key is not a placeholder.
    
    Args:
        api_key: The API key to validate
        
    Raises:
        ValueError: If the API key is still set to a placeholder value
    """
    if api_key and api_key == "<YOUR_API_KEY>":
        raise ValueError(
            "Error: api_key is still set to the placeholder '<YOUR_API_KEY>'. "
            "Please replace it with your actual API key in the configuration file."
        )


def validate_api_config(config) -> None:
    """
    Validate both API endpoint and API key from a configuration object.
    
    Args:
        config: Configuration object with api_endpoint and api_key attributes
        
    Raises:
        ValueError: If any API configuration is still set to placeholder values
    """
    # Validate API endpoint if present
    if hasattr(config, 'api_endpoint') and config.api_endpoint:
        validate_api_endpoint(config.api_endpoint)
    
    # Validate API key if present
    if hasattr(config, 'api_key') and config.api_key:
        validate_api_key(config.api_key)


def validate_structured_output_config(config) -> None:
    """Parse json_schema in place and reject settings it cannot be combined with."""
    if config.json_schema is None and config.json_schema_from_column is None:
        return
    if config.json_schema is not None and config.json_schema_from_column is not None:
        raise ValueError("set json_schema or json_schema_from_column, not both")

    from utils.structured_output import parse_json_schema

    if config.json_schema is not None:
        config.json_schema = parse_json_schema(config.json_schema)
    if config.enable_thinking and not (
        config.user_prompt or config.image_columns or config.video_columns
    ):
        raise ValueError("json_schema with enable_thinking: true needs chat mode (set user_prompt)")
    if config.model is not None and (
        config.api_key is not None or getattr(config, "api_key_env", None) is not None
    ):
        raise ValueError("json_schema is only supported for local models, not API endpoints")


def validate_video_sampling(section: str, has_video_columns: bool, num_frames, fps) -> None:
    """Reject frame-sampling settings that would fail to decode or decode every frame.

    ``section`` prefixes error messages (e.g. ``"data"`` or ``"inference"``).
    ``fps`` still takes priority over ``num_frames`` when both are set.
    """
    if num_frames is not None and (
        isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1
    ):
        raise ValueError(
            f"{section}.video_num_frames must be a positive integer, got {num_frames!r}"
        )
    if fps is not None and (
        isinstance(fps, bool) or not isinstance(fps, Real) or not math.isfinite(fps) or fps <= 0
    ):
        raise ValueError(
            f"{section}.video_fps must be a finite number greater than 0, got {fps!r}"
        )
    if has_video_columns and num_frames is None and fps is None:
        raise ValueError(
            f"Set {section}.video_num_frames or {section}.video_fps when video_columns are "
            "configured; with both unset every frame of each video is decoded. To keep "
            "a video's full frame rate, set video_fps to it."
        )
