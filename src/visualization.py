import plotly.graph_objects as go

def create_3d_trajectory_map(tracks_3d):
    """
    Generates an interactive Plotly 3D scatter plot of the active objects and their forecasted paths.
    
    Parameters:
        tracks_3d: Dictionary of active tracks outputted by the 3D Kalman Filter,
                   in the format: {track_id: {'position': [X, Y, Z], 'trajectory': [[X, Y, Z], ...], 'speed': speed_kmh}}
                   
    Returns:
        fig: Plotly Figure instance
    """
    fig = go.Figure()

    # 1. Graph Camera Position at Origin (0,0,0)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers+text',
        name='Camera',
        text=['CAM'],
        textposition="top center",
        marker=dict(size=10, color='#00CC4F', symbol='diamond')
    ))

    # 2. Graph Active Tracked Objects & Future Paths
    for track_id, data in tracks_3d.items():
        pos = data['position']      # Current [X, Y, Z]
        traj = data['trajectory']    # Predicted 10 frame path [[X, Y, Z], ...]
        speed = data['speed']        # Real-time speed km/h

        # Graph target point
        fig.add_trace(go.Scatter3d(
            x=[pos[0]], y=[pos[1]], z=[pos[2]],
            mode='markers+text',
            name=f"ID {track_id}",
            text=[f"ID:{track_id} ({speed:.1f} km/h)"],
            textposition="top center",
            marker=dict(size=7, color='cyan', symbol='circle')
        ))

        # Graph trajectory line forecasting path
        if len(traj) > 0:
            tx = [pos[0]] + [p[0] for p in traj]
            ty = [pos[1]] + [p[1] for p in traj]
            tz = [pos[2]] + [p[2] for p in traj]

            fig.add_trace(go.Scatter3d(
                x=tx, y=ty, z=tz,
                mode='lines',
                name=f"ID {track_id} Path",
                line=dict(color='yellow', width=4)
            ))

    # Calibrate plot boundaries to maintain view stability
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis=dict(title='Lateral X (m)', range=[-8, 8]),
            yaxis=dict(title='Elevation Y (m)', range=[-4, 4], autorange="reversed"),  # Reverse Y for pinhole coordinate perspective
            zaxis=dict(title='Depth Z (m)', range=[0, 35]),
            aspectmode='manual',
            aspectratio=dict(x=1, y=0.5, z=2)  # Z-axis longer to represent forward depth fields
        ),
        showlegend=False
    )

    return fig
