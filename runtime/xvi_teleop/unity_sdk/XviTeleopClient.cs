// Copyright 2026 XVI Robotics. All rights reserved.
//
// Drop-in Unity C# client for the XVI H2 Holographic Teleoperation Stack.
// Consumes the versioned "xvi.teleop-state/1" WebSocket telemetry stream and
// dispatches safe "xvi.teleop-rpc/1" operator commands (neck_recenter,
// neck_hold, neck_resume, set_hand_profile).
//
// Zero third-party Unity packages required: uses System.Net.WebSockets and
// UnityEngine.JsonUtility. Attach this MonoBehaviour to a persistent HUD
// manager GameObject inside your PICO Unity application.

using System;
using System.Collections.Concurrent;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace XviRobotics.Teleop
{
    [Serializable]
    public sealed class BodyTelemetryDto
    {
        public bool connected;
        public string mode;
        public bool armed;
        public bool play;
        public bool stop;
        public string policy_name;
        public string policy_backend;
        public float loop_hz;
        public float state_age_ms;
        public float[] base_quat_wxyz;
        public string fault_code;
    }

    [Serializable]
    public sealed class HeadTelemetryDto
    {
        public bool enabled;
        public string state;
        public string source_mode;
        public float measured_pitch_rad;
        public float measured_yaw_rad;
        public float command_pitch_rad;
        public float command_yaw_rad;
        public float velocity_pitch_rad_s;
        public float velocity_yaw_rad_s;
        public int watchdog_trips;
        public int rx_valid_count;
        public int rx_rejected_count;
        public int packet_age_ms;
    }

    [Serializable]
    public sealed class SingleHandTelemetryDto
    {
        public string side;
        public bool enabled;
        public bool connected;
        public bool online;
        public bool stale;
        public string profile;
        public float trigger;
        public float grip;
        public float thumb_axis;
        public float mean_closure;
        public string last_error;
    }

    [Serializable]
    public sealed class HandsTelemetryDto
    {
        public bool enabled;
        public string profile;
        public SingleHandTelemetryDto left;
        public SingleHandTelemetryDto right;
    }

    [Serializable]
    public sealed class HolographicTelemetryDto
    {
        public bool enabled;
        public string protocol;
        public string codec;
        public string projection;
        public int eye_width;
        public int eye_height;
        public int fps;
        public bool client_connected;
        public bool video_active;
        public int frames_sent;
        public int expired_frames;
        public float skew_ms;
        public float send_last_ms;
        public bool calibration_verified;
        public bool exposure_sync_verified;
        public string last_error;
    }

    [Serializable]
    public sealed class XrTelemetryDto
    {
        public bool connected;
        public bool headset_fresh;
        public bool body_fresh;
        public bool controller_fresh;
        public float headset_age_ms;
        public float body_age_ms;
        public float controller_age_ms;
        public string session_id;
    }

    [Serializable]
    public sealed class SafetyTelemetryDto
    {
        public bool estop_active;
        public bool single_writer_locked;
        public string hardware_writer_owner;
        public string[] degraded_subsystems;
        public string[] warnings;
    }

    [Serializable]
    public sealed class TeleopStateSnapshotDto
    {
        public string schema;
        public long sequence;
        public long timestamp_monotonic_ns;
        public double timestamp_wall_s;
        public string robot_profile;
        public BodyTelemetryDto body;
        public HeadTelemetryDto head;
        public HandsTelemetryDto hands;
        public HolographicTelemetryDto holographic;
        public XrTelemetryDto xr;
        public SafetyTelemetryDto safety;
    }

    [Serializable]
    public sealed class TeleopRpcReplyDto
    {
        public string schema;
        public string request_id;
        public string action;
        public bool ok;
        public string message;
        public string error;
    }

    /// <summary>
    /// Persistent WebSocket telemetry and safe-RPC client for PICO Unity HUDs.
    /// </summary>
    public sealed class XviTeleopClient : MonoBehaviour
    {
        [Header("Connection")]
        [Tooltip("WebSocket endpoint exposed by xvi_teleop.unity.UnityTelemetryBridge.")]
        [SerializeField]
        private string serverUrl = "ws://127.0.0.1:26800/ws/teleop";

        [Tooltip("Optional shared bearer token configured in UnityConfig.auth_token.")]
        [SerializeField]
        private string authToken = "";

        [SerializeField]
        private float reconnectDelaySeconds = 1.5f;

        /// <summary>Raised on Unity's main thread whenever a fresh telemetry snapshot arrives.</summary>
        public event Action<TeleopStateSnapshotDto> OnStateReceived;

        /// <summary>Raised on Unity's main thread whenever an RPC reply arrives.</summary>
        public event Action<TeleopRpcReplyDto> OnRpcReply;

        /// <summary>Latest received robot/head/hands/holographic snapshot.</summary>
        public TeleopStateSnapshotDto LatestState { get; private set; }

        /// <summary>True while the WebSocket transport is connected.</summary>
        public bool IsConnected => _socket != null && _socket.State == WebSocketState.Open;

        private readonly ConcurrentQueue<string> _incomingMessages = new ConcurrentQueue<string>();
        private readonly ConcurrentQueue<string> _outgoingMessages = new ConcurrentQueue<string>();
        private CancellationTokenSource _cts;
        private ClientWebSocket _socket;

        private void OnEnable()
        {
            _cts = new CancellationTokenSource();
            _ = RunConnectionLoopAsync(_cts.Token);
        }

        private void OnDisable()
        {
            if (_cts != null)
            {
                _cts.Cancel();
                _cts.Dispose();
                _cts = null;
            }
        }

        private void Update()
        {
            while (_incomingMessages.TryDequeue(out string rawJson))
            {
                if (rawJson.Contains("\"xvi.teleop-state/1\""))
                {
                    TeleopStateSnapshotDto snap = JsonUtility.FromJson<TeleopStateSnapshotDto>(rawJson);
                    if (snap != null)
                    {
                        LatestState = snap;
                        OnStateReceived?.Invoke(snap);
                    }
                }
                else if (rawJson.Contains("\"xvi.teleop-rpc/1\""))
                {
                    TeleopRpcReplyDto reply = JsonUtility.FromJson<TeleopRpcReplyDto>(rawJson);
                    if (reply != null)
                    {
                        OnRpcReply?.Invoke(reply);
                    }
                }
            }
        }

        /// <summary>Requests a smooth bounded neck recenter to (0, 0) radians.</summary>
        public string RequestNeckRecenter() => EnqueueRpc("neck_recenter", "{}");

        /// <summary>Requests the neck channel to brake smoothly and hold current angles.</summary>
        public string RequestNeckHold() => EnqueueRpc("neck_hold", "{}");

        /// <summary>Resumes bumpless relative headset neck tracking.</summary>
        public string RequestNeckResume() => EnqueueRpc("neck_resume", "{}");

        /// <summary>Switches active Wuji2 grasp profile ("general_70_100" or "nominal").</summary>
        public string RequestHandProfile(string profile)
        {
            string safeProfile = profile == "nominal" ? "nominal" : "general_70_100";
            return EnqueueRpc("set_hand_profile", "{\"profile\":\"" + safeProfile + "\"}");
        }

        private string EnqueueRpc(string action, string paramsJson)
        {
            string reqId = Guid.NewGuid().ToString("N");
            string json =
                "{\"schema\":\"xvi.teleop-rpc/1\",\"request_id\":\"" + reqId +
                "\",\"action\":\"" + action + "\",\"params\":" + paramsJson + "}";
            _outgoingMessages.Enqueue(json);
            return reqId;
        }

        private async Task RunConnectionLoopAsync(CancellationToken ct)
        {
            byte[] recvBuf = new byte[65536];
            while (!ct.IsCancellationRequested)
            {
                using (ClientWebSocket ws = new ClientWebSocket())
                {
                    _socket = ws;
                    try
                    {
                        string uriText = serverUrl;
                        if (!string.IsNullOrEmpty(authToken))
                        {
                            ws.Options.SetRequestHeader("Authorization", "Bearer " + authToken);
                        }
                        await ws.ConnectAsync(new Uri(uriText), ct);

                        Task sendTask = DrainOutgoingAsync(ws, ct);
                        StringBuilder messageBuilder = new StringBuilder();
                        while (ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
                        {
                            WebSocketReceiveResult result = await ws.ReceiveAsync(
                                new ArraySegment<byte>(recvBuf), ct);
                            if (result.MessageType == WebSocketMessageType.Close)
                            {
                                break;
                            }
                            if (result.MessageType == WebSocketMessageType.Text)
                            {
                                messageBuilder.Append(Encoding.UTF8.GetString(recvBuf, 0, result.Count));
                                if (result.EndOfMessage)
                                {
                                    _incomingMessages.Enqueue(messageBuilder.ToString());
                                    messageBuilder.Clear();
                                }
                            }
                        }
                        await sendTask;
                    }
                    catch (OperationCanceledException)
                    {
                        break;
                    }
                    catch (Exception ex)
                    {
                        Debug.LogWarning("[XviTeleopClient] Disconnected: " + ex.Message);
                    }
                    finally
                    {
                        _socket = null;
                    }
                }
                try
                {
                    await Task.Delay(TimeSpan.FromSeconds(reconnectDelaySeconds), ct);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }
        }

        private async Task DrainOutgoingAsync(ClientWebSocket ws, CancellationToken ct)
        {
            while (ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
            {
                if (_outgoingMessages.TryDequeue(out string payload))
                {
                    byte[] bytes = Encoding.UTF8.GetBytes(payload);
                    await ws.SendAsync(
                        new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, ct);
                }
                else
                {
                    await Task.Delay(15, ct);
                }
            }
        }
    }
}
