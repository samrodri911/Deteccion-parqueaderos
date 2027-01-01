export type Point2D = [number, number];

export interface HealthResponseDTO {
  status: string;
  app_name: string;
  version: string;
  cuda_available: boolean;
  device_label: string;
  yolo_model_present: boolean;
  yolo_model_path: string;
  canonical_integrity_ok: boolean;
  canonical_files_checked: number;
  canonical_spaces_count: number;
  canonical_zones_count: number;
  active_sessions_count: number;
}

export interface LocalVideoCatalogItemDTO {
  file_name: string;
  relative_path: string;
  absolute_path: string;
  size_mb: number;
  source_folder: string;
}

export interface DemoCatalogItemDTO {
  demo_id: string;
  title: string;
  description: string;
  video_path: string;
  has_preconfigured_geometry: boolean;
  geometry_source_label: string;
  spaces_count: number;
}

export interface InstallationDTO {
  installation_id: string;
  name: string;
  description: string;
  camera_count: number;
  configured_camera_count: number;
  configured_space_count: number;
  session_status: string;
  created_at: string;
  updated_at: string;
}

export type OperationalStatus =
  | 'unconfigured'
  | 'available'
  | 'disconnected'
  | 'calibration_pending'
  | 'calibration_invalid'
  | 'configured'
  | 'running'
  | 'reconnecting'
  | 'error';

export interface CameraSourceDTO {
  camera_id: string;
  installation_id: string;
  name: string;
  source_type: 'video_file' | 'webcam' | 'rtsp';
  display_source: string;
  has_credentials: boolean;
  operational_status: OperationalStatus;
  width: number | null;
  height: number | null;
  fps: number | null;
  frame_count: number | null;
  duration_seconds: number | null;
  has_valid_calibration: boolean;
  configured_spaces_count: number;
  geometry_yaml_path: string | null;
  preview_url: string;
  last_error: string | null;
  created_at: string;
  updated_at: string;
}

export interface LiveCameraTestResponse {
  ok: boolean;
  source_type: 'webcam' | 'rtsp';
  display_source: string;
  has_credentials: boolean;
  width: number | null;
  height: number | null;
  fps: number | null;
  message_es: string;
  preview_base64_jpeg: string | null;
}

export interface CalibrationZoneDTO {
  zone_id: string;
  zone_type: string;
  label: string;
  polygon_px: Point2D[];
  polygon_normalized: Point2D[];
}

export interface CalibrationStabilityDTO {
  is_valid: boolean;
  confidence_tier: string;
  status_label_es: string;
  explanation_es: string;
  unit_label_es: string;
  is_metric: boolean;
  can_accept: boolean;
  abstained: boolean;
  hull_area_ratio_of_frame: number;
}

export interface DetectedRowDTO {
  row_id: string;
  active: boolean;
  readiness: string;
  estimated_stall_count: number;
  observed_divider_count: number;
  front_rail_px: Point2D[];
  back_rail_px: Point2D[];
  confidence_tier: string;
  human_reason_es: string;
  is_manual?: boolean;
  preview_polygons_px?: Point2D[][];
  divider_lines_px?: Point2D[][];
  front_points_px?: Point2D[];
  back_points_px?: Point2D[];
  center_px?: Point2D;
}

export interface EditableDividerDTO {
  index: number;
  t_front: number;
  t_back: number;
  p_front_px: Point2D;
  p_back_px: Point2D;
  observed: boolean;
  confidence_tier: string;
}

export interface EditableRowDTO {
  row_id: string;
  front_rail_px: Point2D[];
  back_rail_px: Point2D[];
  dividers: EditableDividerDTO[];
  stall_count: number;
  front_points_px?: Point2D[];
  back_points_px?: Point2D[];
  center_px?: Point2D;
  band_polygon_px?: Point2D[];
}

export interface CalibrationSpaceDTO {
  space_id: string;
  polygon_px: Point2D[];
  polygon_normalized: Point2D[];
  bucket: 'ready' | 'review' | 'conflict';
  origin: string;
  is_accepted: boolean;
  row_id: string | null;
  notes_es: string;
}

export interface CalibrationValidationIssueDTO {
  severity: string;
  space_id: string | null;
  message_es: string;
}

export interface CalibrationWizardStateDTO {
  camera_id: string;
  camera_name: string;
  stage: 'parking_area' | 'calibration' | 'row_detection' | 'space_editing' | 'review_save';
  step_number: number;
  step_title_es: string;
  step_instruction_es: string;
  status_message_es: string;
  reference_resolution: [number, number];
  reference_timestamp_sec: number;
  video_duration_sec: number | null;
  is_video_file: boolean;
  can_undo: boolean;
  can_redo: boolean;
  has_unsaved_changes: boolean;
  reference_image_url: string;
  rectified_preview_url: string;
  search_roi_px: Point2D[];
  extra_rois_px: Point2D[][];
  zones: CalibrationZoneDTO[];
  calibration_quad_px: Point2D[];
  projected_grid_lines_px: Point2D[][];
  stall_angle_deg: number;
  plane_unit: string;
  stability: CalibrationStabilityDTO | null;
  detected_rows: DetectedRowDTO[];
  selected_row_id?: string | null;
  abstained_row_notes_es?: string[];
  editable_rows: EditableRowDTO[];
  spaces: CalibrationSpaceDTO[];
  selected_space_id: string | null;
  bucket_counts: { ready: number; review: number; conflicts: number };
  validation_issues: CalibrationValidationIssueDTO[];
  saved_yaml_path: string | null;
}

export interface OccupancySummaryDTO {
  total_spaces: number;
  free_count: number;
  occupied_count: number;
  unknown_count: number;
  decided_spaces: number;
  occupancy_rate_over_decided: number | null;
  occupancy_rate_over_total: number;
}

export type OccupancyStatus = 'FREE' | 'OCCUPIED' | 'UNKNOWN';

export interface SpaceOccupancyDTO {
  global_space_id: string;
  local_space_id: string;
  camera_id: string;
  status: OccupancyStatus;
  status_label_es: string;
  evidence_solidity_score: number;
  instant_visibility: number;
  contributing_cameras: string[];
  associated_track_ids: number[];
  polygon_normalized: Point2D[];
  polygon_px: Point2D[];
  reason_es: string;
  last_change_timestamp: number | null;
  frames_in_current_state: number;
  seconds_in_current_state: number;
  unknown_reason_code?: string;
  pedestrian_count?: number;
}

export interface TransitionEventDTO {
  global_space_id: string;
  local_space_id: string;
  camera_id: string;
  previous_status: string;
  new_status: string;
  timestamp: number;
  evidence_solidity_score: number;
  reason_es: string;
}

export interface CameraRuntimeHealthDTO {
  camera_id: string;
  name: string;
  source_type: string;
  status: string;
  width: number | null;
  height: number | null;
  capture_fps: number;
  processing_fps: number;
  inference_ms: number;
  frames_processed: number;
  active_vehicles_count: number;
  active_pedestrians_count?: number;
  has_valid_calibration: boolean;
  spaces_count: number;
  stream_url: string;
  snapshot_url: string;
  last_error: string | null;
}

export interface SessionStateDTO {
  installation_id: string;
  status: 'stopped' | 'starting' | 'running' | 'paused' | 'error';
  started_at: string | null;
  updated_at: string;
  frame_step: number;
  loop_video: boolean;
  show_vehicle_boxes: boolean;
  summary: OccupancySummaryDTO;
  cameras: CameraRuntimeHealthDTO[];
  spaces: SpaceOccupancyDTO[];
  recent_transitions: TransitionEventDTO[];
  errors: string[];
}

export interface ProjectedSpaceHomographyDTO {
  space_id: string;
  global_space_id: string;
  canvas_polygon_px: Point2D[];
  status: OccupancyStatus;
  status_label_es: string;
  evidence_solidity_score: number | null;
  projection_reliable: boolean;
  outside_hull_ratio: number;
  diagnosis_flags: string[];
  diagnosis_summary_es: string;
}

export interface ProjectedZoneHomographyDTO {
  zone_id: string;
  zone_type: string;
  label: string;
  canvas_polygon_px: Point2D[];
}

export interface ProjectedVehicleHomographyDTO {
  track_id: number;
  vehicle_class: string;
  canvas_contact_px: Point2D;
}

export interface HomographyViewDTO {
  camera_id: string;
  camera_name: string;
  has_valid_calibration: boolean;
  invalid_reason_es: string | null;
  canvas_width: number;
  canvas_height: number;
  plane_unit: string;
  unit_label_es: string;
  parallax_disclaimer_es: string;
  rectified_image_url: string;
  calibration_quad_canvas_px: Point2D[];
  spaces: ProjectedSpaceHomographyDTO[];
  zones: ProjectedZoneHomographyDTO[];
  projected_vehicles: ProjectedVehicleHomographyDTO[];
  recommendations_es: string[];
  is_live_session: boolean;
}

export type AppSection =
  | 'home'
  | 'sources'
  | 'calibration'
  | 'monitoring'
  | 'homography'
  | 'settings';
