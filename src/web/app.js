// Live hand-skeleton overlay front-end.
//
// Connects to the pose worker's WebSocket (WEBSOCKET_URL). The worker sends ONE message PER HAND
// per frame — {keypoints, handedness, confidence, ts, ...} — and this page renders EVERY active
// hand's canonical 21-keypoint skeleton on a <canvas> via requestAnimationFrame. Each hand is
// stored under its handedness ("Left"/"Right") and expired if it hasn't been seen recently.
//
// Contract values (keypoint layout, skeleton topology, endpoint) come from constants.js —
// they are the single source of truth and are NEVER redefined here.

import { KEYPOINT_NAMES, SKELETON_EDGES, WEBSOCKET_URL } from "./constants.js";

const NUM_KEYPOINTS = KEYPOINT_NAMES.length; // 21

// --------------------------------------------------------------------------------------------- //
// Drawing configuration (all visual constants gathered here, no magic numbers in the draw code)  //
// --------------------------------------------------------------------------------------------- //
const KEYPOINT_RADIUS_PIXELS = 5;
const WRIST_RADIUS_PIXELS = 7; // the wrist hub is drawn slightly larger
const BONE_LINE_WIDTH_PIXELS = 3;
const KEYPOINT_OUTLINE_WIDTH_PIXELS = 1.5;
const KEYPOINT_OUTLINE_COLOR = "#010409";
const WRIST_FILL_COLOR = "#e6edf3"; // the wrist hub stays white on every hand for readability
const WRIST_INDEX = 0;

// Per-hand skeleton colours so the two hands are visually distinguishable when both are on screen.
const RIGHT_HAND_COLOR = "#39d3e3"; // cyan
const LEFT_HAND_COLOR = "#f0883e"; // orange
const UNKNOWN_HAND_COLOR = "#8b949e"; // fallback when handedness is neither "Left" nor "Right"

/**
 * Map a handedness string to the skeleton colour used for that hand's bones and keypoint dots.
 */
function colorForHandedness(handedness) {
  if (handedness === "Right") return RIGHT_HAND_COLOR;
  if (handedness === "Left") return LEFT_HAND_COLOR;
  return UNKNOWN_HAND_COLOR;
}

// --------------------------------------------------------------------------------------------- //
// Reconnect configuration (exponential backoff with a cap)                                       //
// --------------------------------------------------------------------------------------------- //
const INITIAL_RECONNECT_DELAY_MS = 500;
const MAX_RECONNECT_DELAY_MS = 10000;
const RECONNECT_BACKOFF_MULTIPLIER = 2;

// --------------------------------------------------------------------------------------------- //
// DOM references                                                                                 //
// --------------------------------------------------------------------------------------------- //
const overlayCanvas = document.getElementById("overlay-canvas");
const drawingContext = overlayCanvas.getContext("2d");
const connectionTile = document.getElementById("connection-tile");
const connectionValueElement = document.getElementById("connection-value");
const fpsValueElement = document.getElementById("fps-value");
const latencyValueElement = document.getElementById("latency-value");
const handednessValueElement = document.getElementById("handedness-value");
const confidenceValueElement = document.getElementById("confidence-value");
const gestureValueElement = document.getElementById("gesture-value");
const dynamicValueElement = document.getElementById("dynamic-value");
const interactionValueElement = document.getElementById("interaction-value");
const twoHandValueElement = document.getElementById("two-hand-value");
const endpointLabelElement = document.getElementById("endpoint-label");

// Friendly display names for the Apple-Vision-Pro interaction label space (constants.INTERACTION_
// CLASSES). "none" is a real label meaning "no interaction", shown as a dash. Anything not in the
// map (an unknown future label) falls back to the raw string so it is still visible.
const INTERACTION_FRIENDLY_LABELS = {
  none: "—",
  tap: "Tap",
  double_tap: "Double tap",
  hold: "Hold",
  drag: "Drag",
  two_hand_zoom_in: "Zoom in",
  two_hand_zoom_out: "Zoom out",
  two_hand_rotate_cw: "Rotate CW",
  two_hand_rotate_ccw: "Rotate CCW",
  two_hand_pan: "Pan",
};

/**
 * Translate a raw interaction label into a friendly display name. Unknown labels pass through.
 */
function friendlyInteractionLabel(rawLabel) {
  if (typeof rawLabel !== "string" || rawLabel.length === 0) {
    return undefined;
  }
  return Object.prototype.hasOwnProperty.call(INTERACTION_FRIENDLY_LABELS, rawLabel)
    ? INTERACTION_FRIENDLY_LABELS[rawLabel]
    : rawLabel;
}

if (endpointLabelElement) {
  endpointLabelElement.textContent = WEBSOCKET_URL;
}

// --------------------------------------------------------------------------------------------- //
// Shared rendering state                                                                         //
// --------------------------------------------------------------------------------------------- //
// The worker emits one message per hand, so we keep the freshest pose for EACH handedness.
// Each entry is { msg, lastSeen } where `lastSeen` is a performance.now() timestamp (same clock
// as the render loop) used to expire hands that have stopped streaming. The WebSocket handler
// writes these; the requestAnimationFrame loop reads them. This decouples network rate from render
// rate (we always draw the freshest pose per hand).
const handMessages = { Left: null, Right: null };

// How long a hand stays on screen after its last message before we stop drawing it.
const HAND_EXPIRY_MS = 500;

// Handedness of the most recently received message — drives which hand's gesture/dynamic/
// interaction values populate the (single) status tiles.
let mostRecentHandedness = null;

// Render-FPS bookkeeping: count frames over a sliding ~1s window.
let framesSinceLastFpsSample = 0;
let lastFpsSampleTimestampMs = performance.now();
let measuredRenderFps = 0;
const FPS_SAMPLE_INTERVAL_MS = 1000;

// Latency / message-rate bookkeeping.
let messagesSinceLastRateSample = 0;
let lastRateSampleTimestampMs = performance.now();
let measuredMessageRatePerSecond = 0;
// Whether the `ts` field looks like epoch seconds (lets us show true end-to-end latency).
// If `ts` is something else (e.g. a monotonic clock), we fall back to showing message rate.
let timestampLooksLikeEpochSeconds = false;
let lastEndToEndLatencyMs = null;

// Reconnect bookkeeping.
let webSocket = null;
let currentReconnectDelayMs = INITIAL_RECONNECT_DELAY_MS;
let pendingReconnectTimerId = null;
let hasEverConnected = false;

// --------------------------------------------------------------------------------------------- //
// Status indicator helpers                                                                       //
// --------------------------------------------------------------------------------------------- //
/**
 * Reflect the WebSocket connection state in the status tile (text + colour via data attribute).
 * @param {"connecting"|"connected"|"reconnecting"|"disconnected"|"error"} connectionState
 * @param {string} labelText
 */
function setConnectionState(connectionState, labelText) {
  connectionTile.setAttribute("data-connection-state", connectionState);
  connectionValueElement.textContent = labelText;
}

/**
 * Format a `label (NN%)` string from an optional label + a [0,1] confidence, or "—" when the
 * label is absent. Used by the gesture and dynamic-gesture tiles.
 */
function formatLabelWithPercent(label, confidence) {
  if (typeof label !== "string" || label.length === 0) {
    return "—";
  }
  if (Number.isFinite(confidence)) {
    return `${label} (${Math.round(confidence * 100)}%)`;
  }
  return label;
}

/**
 * Format a `label (value)` string from an optional label + a raw (NON-percentage) magnitude, or
 * "—" when the label is absent. Used by the interaction tile.
 */
function formatLabelWithRawValue(label, rawValue) {
  // "—" is the friendly rendering of "none" (no interaction); show it bare, without a value.
  if (typeof label !== "string" || label.length === 0 || label === "—") {
    return "—";
  }
  if (Number.isFinite(rawValue)) {
    return `${label} (${rawValue.toFixed(2)})`;
  }
  return label;
}

/**
 * Recompute the per-hand status tiles from current state. Must run in the render loop (not on
 * message arrival) so the tiles reflect expiry — e.g. "Left + Right" collapses to "Right" once the
 * left hand stops streaming, and the gesture tiles clear when no hand is active.
 *
 * @param {string[]} activeHandednessList - handedness keys whose pose is currently on screen.
 */
function refreshHandStatusTiles(activeHandednessList) {
  // Handedness tile: list every active hand, e.g. "Left + Right".
  handednessValueElement.textContent =
    activeHandednessList.length > 0 ? activeHandednessList.join(" + ") : "—";

  // The remaining tiles show one hand's values: prefer the most recent hand if it is still
  // active, otherwise any active hand, otherwise nothing.
  let displayedHandedness = null;
  if (mostRecentHandedness !== null && activeHandednessList.includes(mostRecentHandedness)) {
    displayedHandedness = mostRecentHandedness;
  } else if (activeHandednessList.length > 0) {
    displayedHandedness = activeHandednessList[0];
  }

  // Two-Hand tile: the fused interaction rides on the per-hand messages and may appear on EITHER
  // hand, so scan every active hand (not just the displayed one) for it. First match wins.
  refreshTwoHandTile(activeHandednessList);

  const entry = displayedHandedness === null ? null : handMessages[displayedHandedness];
  const message = entry === null ? null : entry.msg;

  if (message === null) {
    confidenceValueElement.textContent = "—";
    gestureValueElement.textContent = "—";
    dynamicValueElement.textContent = "—";
    interactionValueElement.textContent = "—";
    return;
  }

  confidenceValueElement.textContent = Number.isFinite(message.confidence)
    ? `${Math.round(message.confidence * 100)}%`
    : "—";
  gestureValueElement.textContent = formatLabelWithPercent(message.gesture, message.gestureConfidence);
  dynamicValueElement.textContent = formatLabelWithPercent(
    message.dynamicGesture,
    message.dynamicGestureConfidence,
  );
  // Single-hand interaction shown with a friendly label + its raw magnitude.
  interactionValueElement.textContent = formatLabelWithRawValue(
    friendlyInteractionLabel(message.interaction),
    message.interactionValue,
  );
}

/**
 * Populate the prominent Two-Hand tile by scanning every active hand for a fused two-hand
 * interaction. Clears to "—" when no active hand carries one.
 *
 * @param {string[]} activeHandednessList
 */
function refreshTwoHandTile(activeHandednessList) {
  for (const handedness of activeHandednessList) {
    const entry = handMessages[handedness];
    const message = entry === null ? null : entry.msg;
    if (message !== null && typeof message.twoHandInteraction === "string") {
      twoHandValueElement.textContent = formatLabelWithRawValue(
        friendlyInteractionLabel(message.twoHandInteraction),
        message.twoHandValue,
      );
      return;
    }
  }
  twoHandValueElement.textContent = "—";
}

// --------------------------------------------------------------------------------------------- //
// Message validation + reshaping                                                                 //
// --------------------------------------------------------------------------------------------- //
/**
 * Parse and validate a raw WebSocket text frame into a normalized message object, or return null
 * if it is malformed. We accept only flat keypoint arrays whose length is exactly 21*2 or 21*3.
 *
 * @param {string} rawTextFrame
 * @returns {{points: Array<{x:number,y:number,z:number}>, coordDim:number,
 *            handedness:string, confidence:number, ts:number,
 *            gesture:(string|undefined), gestureConfidence:number,
 *            dynamicGesture:(string|undefined), dynamicGestureConfidence:number,
 *            interaction:(string|undefined), interactionValue:number} | null}
 */
function parseKeypointMessage(rawTextFrame) {
  let decoded;
  try {
    decoded = JSON.parse(rawTextFrame);
  } catch (jsonParseError) {
    return null; // not valid JSON — ignore silently
  }

  if (decoded === null || typeof decoded !== "object") {
    return null;
  }

  const flatKeypoints = decoded.keypoints;
  if (!Array.isArray(flatKeypoints) || flatKeypoints.length === 0) {
    return null;
  }

  // coord_dim = keypoints.length / 21. Only 2D and 3D layouts are supported.
  const coordDim = flatKeypoints.length / NUM_KEYPOINTS;
  if (coordDim !== 2 && coordDim !== 3) {
    return null;
  }

  // Reshape the flat row-major array into 21 {x, y, z} points. z is 0 for the 2D case.
  const points = new Array(NUM_KEYPOINTS);
  for (let keypointIndex = 0; keypointIndex < NUM_KEYPOINTS; keypointIndex += 1) {
    const baseOffset = keypointIndex * coordDim;
    const x = flatKeypoints[baseOffset];
    const y = flatKeypoints[baseOffset + 1];
    const z = coordDim === 3 ? flatKeypoints[baseOffset + 2] : 0;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return null; // a non-finite coordinate makes the whole frame untrustworthy
    }
    points[keypointIndex] = { x, y, z };
  }

  const handedness = typeof decoded.handedness === "string" ? decoded.handedness : "";
  const confidence = Number.isFinite(decoded.confidence) ? decoded.confidence : NaN;
  const ts = Number.isFinite(decoded.ts) ? decoded.ts : NaN;

  // Optional classification fields — tolerated when absent (pose-only payloads omit them entirely).
  const gesture = typeof decoded.gesture === "string" ? decoded.gesture : undefined;
  const gestureConfidence = Number.isFinite(decoded.gesture_confidence)
    ? decoded.gesture_confidence
    : NaN;

  const dynamicGesture =
    typeof decoded.dynamic_gesture === "string" ? decoded.dynamic_gesture : undefined;
  const dynamicGestureConfidence = Number.isFinite(decoded.dynamic_gesture_confidence)
    ? decoded.dynamic_gesture_confidence
    : NaN;

  const interaction = typeof decoded.interaction === "string" ? decoded.interaction : undefined;
  // interaction_value is a raw magnitude (NOT a percentage), so it is shown verbatim.
  const interactionValue = Number.isFinite(decoded.interaction_value)
    ? decoded.interaction_value
    : NaN;

  // Optional real-position placement: the hand's crop box in FULL-FRAME px + the frame size.
  // We only treat them as usable when ALL four crop edges and both frame dimensions are finite
  // (and the frame size is non-zero); otherwise the renderer falls back to crop-relative mapping.
  const cropLeft = Number.isFinite(decoded.crop_left) ? decoded.crop_left : NaN;
  const cropTop = Number.isFinite(decoded.crop_top) ? decoded.crop_top : NaN;
  const cropRight = Number.isFinite(decoded.crop_right) ? decoded.crop_right : NaN;
  const cropBottom = Number.isFinite(decoded.crop_bottom) ? decoded.crop_bottom : NaN;
  const frameWidth = Number.isFinite(decoded.frame_width) ? decoded.frame_width : NaN;
  const frameHeight = Number.isFinite(decoded.frame_height) ? decoded.frame_height : NaN;
  const hasRealPosition =
    Number.isFinite(cropLeft) &&
    Number.isFinite(cropTop) &&
    Number.isFinite(cropRight) &&
    Number.isFinite(cropBottom) &&
    frameWidth > 0 &&
    frameHeight > 0;

  // Optional fused two-hand interaction. Rides on the per-hand messages.
  const twoHandInteraction =
    typeof decoded.two_hand_interaction === "string" ? decoded.two_hand_interaction : undefined;
  const twoHandValue = Number.isFinite(decoded.two_hand_value) ? decoded.two_hand_value : NaN;

  return {
    points,
    coordDim,
    handedness,
    confidence,
    ts,
    gesture,
    gestureConfidence,
    dynamicGesture,
    dynamicGestureConfidence,
    interaction,
    interactionValue,
    // Real-position placement (only meaningful when hasRealPosition is true).
    hasRealPosition,
    cropLeft,
    cropTop,
    cropRight,
    cropBottom,
    frameWidth,
    frameHeight,
    // Fused two-hand interaction.
    twoHandInteraction,
    twoHandValue,
  };
}

// Rough lower bound for "this looks like epoch seconds": ~ year 2001. Anything above this we
// treat as a real wall-clock timestamp and compute end-to-end latency from it.
const EPOCH_SECONDS_PLAUSIBILITY_THRESHOLD = 1_000_000_000;

/**
 * Update latency / message-rate state from a freshly received message.
 */
function recordMessageTiming(message) {
  messagesSinceLastRateSample += 1;

  if (Number.isFinite(message.ts) && message.ts > EPOCH_SECONDS_PLAUSIBILITY_THRESHOLD) {
    // ts is epoch seconds → end-to-end latency = wall-clock now minus the message timestamp.
    timestampLooksLikeEpochSeconds = true;
    const nowEpochMs = Date.now();
    lastEndToEndLatencyMs = nowEpochMs - message.ts * 1000;
  }
}

// --------------------------------------------------------------------------------------------- //
// Canvas rendering                                                                               //
// --------------------------------------------------------------------------------------------- //
// The canvas internal buffer starts at the frame default set in index.html (640x480 = 4:3) and is
// resized to the real frame size below once a message reveals it. No default frame size is needed
// here because the mappers always read the live overlayCanvas.width/height.

/**
 * Ensure the canvas internal buffer matches the capture frame size revealed by a message, so a
 * frame-pixel coordinate maps 1:1 to a canvas pixel (cx = fx). CSS scales the buffer wide on
 * screen. Reassigning canvas.width/height clears the context, so we only do it when the size
 * actually changes (we redraw every frame regardless).
 *
 * @param {number} frameWidth
 * @param {number} frameHeight
 */
function ensureCanvasMatchesFrame(frameWidth, frameHeight) {
  if (!(frameWidth > 0) || !(frameHeight > 0)) {
    return;
  }
  if (overlayCanvas.width !== frameWidth || overlayCanvas.height !== frameHeight) {
    overlayCanvas.width = frameWidth;
    overlayCanvas.height = frameHeight;
  }
}

/**
 * Map one hand's crop-relative keypoints to canvas-pixel {x, y} points.
 *
 * When the message carries a real crop box + frame size we place the hand at its TRUE frame
 * location: crop-relative [0,1] -> frame px -> canvas px. This separates the two hands instead of
 * scaling both to fill the whole canvas. Otherwise we fall back to the legacy crop-relative
 * mapping (x*canvas.width, y*canvas.height) so a pose-only payload still renders.
 *
 * @param {{points: Array<{x:number,y:number}>, hasRealPosition:boolean, cropLeft:number,
 *          cropTop:number, cropRight:number, cropBottom:number,
 *          frameWidth:number, frameHeight:number}} message
 * @returns {Array<{x:number,y:number}>} canvas-pixel points, one per keypoint.
 */
function mapHandPointsToCanvas(message) {
  const canvasWidth = overlayCanvas.width;
  const canvasHeight = overlayCanvas.height;

  if (message.hasRealPosition) {
    const cropWidth = message.cropRight - message.cropLeft;
    const cropHeight = message.cropBottom - message.cropTop;
    return message.points.map((point) => {
      const frameX = message.cropLeft + point.x * cropWidth;
      const frameY = message.cropTop + point.y * cropHeight;
      return {
        x: (frameX / message.frameWidth) * canvasWidth,
        y: (frameY / message.frameHeight) * canvasHeight,
      };
    });
  }

  // Legacy fallback: treat the crop as the whole canvas.
  return message.points.map((point) => ({
    x: point.x * canvasWidth,
    y: point.y * canvasHeight,
  }));
}

function clearCanvas() {
  drawingContext.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

/**
 * Draw the skeleton bones (edges) connecting pre-mapped canvas-pixel points, in the hand colour.
 */
function drawSkeletonBones(canvasPoints, handColor) {
  drawingContext.lineWidth = BONE_LINE_WIDTH_PIXELS;
  drawingContext.lineCap = "round";
  drawingContext.strokeStyle = handColor;

  for (const edge of SKELETON_EDGES) {
    const parentPoint = canvasPoints[edge[0]];
    const childPoint = canvasPoints[edge[1]];

    drawingContext.beginPath();
    drawingContext.moveTo(parentPoint.x, parentPoint.y);
    drawingContext.lineTo(childPoint.x, childPoint.y);
    drawingContext.stroke();
  }
}

/**
 * Draw the 21 keypoints as filled, outlined circles from pre-mapped canvas-pixel points, in the
 * hand colour. The wrist hub is larger and white so it reads as the root on either hand.
 */
function drawKeypointDots(canvasPoints, handColor) {
  drawingContext.lineWidth = KEYPOINT_OUTLINE_WIDTH_PIXELS;
  drawingContext.strokeStyle = KEYPOINT_OUTLINE_COLOR;

  for (let keypointIndex = 0; keypointIndex < canvasPoints.length; keypointIndex += 1) {
    const point = canvasPoints[keypointIndex];
    const isWrist = keypointIndex === WRIST_INDEX;
    const radius = isWrist ? WRIST_RADIUS_PIXELS : KEYPOINT_RADIUS_PIXELS;

    drawingContext.fillStyle = isWrist ? WRIST_FILL_COLOR : handColor;
    drawingContext.beginPath();
    drawingContext.arc(point.x, point.y, radius, 0, Math.PI * 2);
    drawingContext.fill();
    drawingContext.stroke();
  }
}

/**
 * Render one frame: clear, then draw every hand whose pose is still within the expiry window,
 * each in its per-hand colour. Returns the list of handedness keys that were drawn so the caller
 * can refresh the status tiles (and clear/expire them) from the same observation.
 *
 * @param {number} nowMs - performance.now() timestamp for this frame (same clock as `lastSeen`).
 * @returns {string[]} handedness keys drawn this frame.
 */
function renderActiveHands(nowMs) {
  // Adopt the capture frame size from any fresh hand so frame px map 1:1 to canvas px. Both hands
  // of a frame share the same frame size, so the last fresh one wins (they agree).
  for (const handedness of Object.keys(handMessages)) {
    const entry = handMessages[handedness];
    if (entry !== null && nowMs - entry.lastSeen <= HAND_EXPIRY_MS && entry.msg.hasRealPosition) {
      ensureCanvasMatchesFrame(entry.msg.frameWidth, entry.msg.frameHeight);
    }
  }

  clearCanvas();
  const activeHandednessList = [];

  for (const handedness of Object.keys(handMessages)) {
    const entry = handMessages[handedness];
    if (entry === null || nowMs - entry.lastSeen > HAND_EXPIRY_MS) {
      continue; // never seen, or stale → don't draw and don't list as active
    }
    const handColor = colorForHandedness(handedness);
    const canvasPoints = mapHandPointsToCanvas(entry.msg);
    drawSkeletonBones(canvasPoints, handColor);
    drawKeypointDots(canvasPoints, handColor);
    activeHandednessList.push(handedness);
  }

  return activeHandednessList;
}

// --------------------------------------------------------------------------------------------- //
// Status text refresh (FPS / latency), driven once per sample interval                           //
// --------------------------------------------------------------------------------------------- //
function refreshFpsAndLatencyDisplay(nowMs) {
  // Render FPS: frames drawn per second.
  framesSinceLastFpsSample += 1;
  const elapsedSinceFpsSampleMs = nowMs - lastFpsSampleTimestampMs;
  if (elapsedSinceFpsSampleMs >= FPS_SAMPLE_INTERVAL_MS) {
    measuredRenderFps = (framesSinceLastFpsSample * 1000) / elapsedSinceFpsSampleMs;
    framesSinceLastFpsSample = 0;
    lastFpsSampleTimestampMs = nowMs;
    fpsValueElement.textContent = measuredRenderFps.toFixed(0);
  }

  // Message rate: messages received per second (used as latency fallback).
  const elapsedSinceRateSampleMs = nowMs - lastRateSampleTimestampMs;
  if (elapsedSinceRateSampleMs >= FPS_SAMPLE_INTERVAL_MS) {
    measuredMessageRatePerSecond = (messagesSinceLastRateSample * 1000) / elapsedSinceRateSampleMs;
    messagesSinceLastRateSample = 0;
    lastRateSampleTimestampMs = nowMs;

    // Prefer true end-to-end latency when `ts` is epoch seconds; otherwise show message rate.
    if (timestampLooksLikeEpochSeconds && lastEndToEndLatencyMs !== null) {
      latencyValueElement.textContent = `${Math.max(0, Math.round(lastEndToEndLatencyMs))} ms`;
    } else {
      latencyValueElement.textContent = `${measuredMessageRatePerSecond.toFixed(0)} msg/s`;
    }
  }
}

// --------------------------------------------------------------------------------------------- //
// requestAnimationFrame loop                                                                     //
// --------------------------------------------------------------------------------------------- //
function renderLoop() {
  const nowMs = performance.now();
  const activeHandednessList = renderActiveHands(nowMs);
  refreshHandStatusTiles(activeHandednessList);
  refreshFpsAndLatencyDisplay(nowMs);
  window.requestAnimationFrame(renderLoop);
}

// --------------------------------------------------------------------------------------------- //
// WebSocket lifecycle with exponential-backoff auto-reconnect                                    //
// --------------------------------------------------------------------------------------------- //
function scheduleReconnect() {
  if (pendingReconnectTimerId !== null) {
    return; // a reconnect is already queued
  }
  const delayMs = currentReconnectDelayMs;
  setConnectionState("reconnecting", `Reconnecting in ${(delayMs / 1000).toFixed(1)}s…`);

  pendingReconnectTimerId = window.setTimeout(() => {
    pendingReconnectTimerId = null;
    openWebSocket();
  }, delayMs);

  // Grow the delay for the next attempt, capped.
  currentReconnectDelayMs = Math.min(
    currentReconnectDelayMs * RECONNECT_BACKOFF_MULTIPLIER,
    MAX_RECONNECT_DELAY_MS,
  );
}

function openWebSocket() {
  setConnectionState(hasEverConnected ? "reconnecting" : "connecting", "Connecting…");

  try {
    webSocket = new WebSocket(WEBSOCKET_URL);
  } catch (constructError) {
    // Constructor can throw on a malformed URL; treat as an error and back off.
    setConnectionState("error", "Connection error");
    scheduleReconnect();
    return;
  }

  webSocket.addEventListener("open", () => {
    hasEverConnected = true;
    currentReconnectDelayMs = INITIAL_RECONNECT_DELAY_MS; // reset backoff on a healthy connection
    setConnectionState("connected", "Connected");
  });

  webSocket.addEventListener("message", (messageEvent) => {
    // We only expect text frames carrying JSON. Ignore anything non-string defensively.
    if (typeof messageEvent.data !== "string") {
      return;
    }
    const parsedMessage = parseKeypointMessage(messageEvent.data);
    if (parsedMessage === null) {
      return; // malformed — ignore, keep the previous poses on screen
    }
    // Route the message into its hand slot. We only manage "Left"/"Right"; anything else is
    // ignored so we never write into an untracked slot that the render loop won't expire.
    if (!Object.prototype.hasOwnProperty.call(handMessages, parsedMessage.handedness)) {
      return;
    }
    handMessages[parsedMessage.handedness] = {
      msg: parsedMessage,
      lastSeen: performance.now(), // same clock the render loop uses for expiry
    };
    mostRecentHandedness = parsedMessage.handedness;
    recordMessageTiming(parsedMessage);
  });

  webSocket.addEventListener("error", () => {
    // The browser fires a generic error event; close handling drives the reconnect.
    setConnectionState("error", "Connection error");
  });

  webSocket.addEventListener("close", () => {
    setConnectionState("disconnected", "Disconnected");
    scheduleReconnect();
  });
}

// --------------------------------------------------------------------------------------------- //
// Boot                                                                                           //
// --------------------------------------------------------------------------------------------- //
openWebSocket();
window.requestAnimationFrame(renderLoop);
