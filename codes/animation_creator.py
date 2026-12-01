import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def animate_trajectory(
    npz_path,
    model,
    init_date,
    lead_time,
    isobar,
    spat_res,
    area="trade",
    out_path=None,
    fps=12,
    dpi=150,
    show_all_particles=False,
):
    """
    Loads a saved trajectory .npz file and renders an animation of every saved timestep.
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Trajectory file not found: {npz_path}")

    # allow_pickle=True is required because lons/lats are 1D object arrays of variable-length arrays
    data = np.load(npz_path, allow_pickle=True)
    time_arr = data["time"]       # simulation time in seconds
    lons_list = data["lons"]      # list/object array of 1D arrays
    lats_list = data["lats"]      # list/object array of 1D arrays

    n_frames = len(time_arr)
    print(f"Loaded {n_frames} timesteps from {npz_path}")

    # Calculate global map extent across all timesteps (1-degree buffer)
    all_lons = np.concatenate(lons_list)
    all_lats = np.concatenate(lats_list)
    min_lon, max_lon = all_lons.min() - 1.0, all_lons.max() + 1.0
    min_lat, max_lat = all_lats.min() - 1.0, all_lats.max() + 1.0

    # Set up map once (reusing artists across frames is much faster than redrawing Cartopy)
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent([min_lon, max_lon, min_lat, max_lat], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e0f2fe", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333", zorder=1)
    ax.add_feature(cfeature.BORDERS, linestyle=":", alpha=0.5, zorder=1)

    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.6, linestyle="--", zorder=2)
    gl.top_labels = False
    gl.right_labels = False

    # Static reference line for t = 0 h
    ax.plot(
        lons_list[0],
        lats_list[0],
        transform=ccrs.PlateCarree(),
        color="green",
        linestyle="--",
        linewidth=1.5,
        alpha=0.55,
        label="Kezdeti fonal (0 h)",
        zorder=3,
    )

    # Dynamic artists updated on every frame
    (yarn_line,) = ax.plot(
        [],
        [],
        transform=ccrs.PlateCarree(),
        color="crimson",
        linewidth=2.0,
        label="Aktuális fonal",
        zorder=4,
    )
    endpoints_scatter = ax.scatter(
        [],
        [],
        transform=ccrs.PlateCarree(),
        color="darkred",
        s=25,
        zorder=5,
        label="Végpontok",
    )

    if show_all_particles:
        particles_scatter = ax.scatter(
            [],
            [],
            transform=ccrs.PlateCarree(),
            color="darkred",
            s=4,
            alpha=0.6,
            zorder=4,
        )

    ax.legend(loc="upper right")
    title_obj = ax.set_title("", fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()

    def init():
        yarn_line.set_data([], [])
        endpoints_scatter.set_offsets(np.empty((0, 2)))
        if show_all_particles:
            particles_scatter.set_offsets(np.empty((0, 2)))
            return yarn_line, endpoints_scatter, particles_scatter, title_obj
        return yarn_line, endpoints_scatter, title_obj

    def update(frame):
        lons = lons_list[frame]
        lats = lats_list[frame]
        hours = time_arr[frame] / 3600.0

        yarn_line.set_data(lons, lats)
        endpoints_scatter.set_offsets(
            np.column_stack(([lons[0], lons[-1]], [lats[0], lats[-1]]))
        )

        title_obj.set_text(
            f"Részecske trajektória (ECMWF-{model.upper()}, {spat_res}°, {isobar} hPa)\n"
            f"Idő: +{hours:.1f} h / {lead_time} h  |  Részecskék száma: {len(lons)}"
        )

        if show_all_particles:
            particles_scatter.set_offsets(np.column_stack((lons, lats)))
            return yarn_line, endpoints_scatter, particles_scatter, title_obj

        return yarn_line, endpoints_scatter, title_obj

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        init_func=init,
        blit=False,  # blit=False works reliably with Cartopy GeoAxes and dynamic titles
        interval=1000 / fps,
    )

    if out_path is None:
        res_str = str(spat_res).replace(".", "")
        out_path = f"animations/{area}/anim_{isobar}hPa_{lead_time}h_{model}_{init_date}_{res_str}.mp4"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Rendering animation to {out_path}...")
    if out_path.endswith(".mp4"):
        try:
            writer = animation.FFMpegWriter(fps=fps, bitrate=2500)
            ani.save(out_path, writer=writer, dpi=dpi)
        except FileNotFoundError:
            gif_path = out_path.rsplit(".", 1)[0] + ".gif"
            print(f"FFmpeg not found; falling back to GIF: {gif_path}")
            ani.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
            out_path = gif_path
    else:
        ani.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    print(f"Done: {out_path}")
    return out_path


if __name__ == "__main__":
    init_date = 20261001
    lead_time = 168
    isobar = 850
    spat_res = 0.005
    res_str = str(spat_res).replace(".", "")
    area = "trade"

    for model in ["aifs", "ifs"]:
        npz_file = f"/home/opagota/model2d/traj_sols/{area}/trajectory_solution_{lead_time}h_{isobar}hPa_{init_date}_{model}_{res_str}.npz"
        animate_trajectory(
            npz_path=npz_file,
            model=model,
            init_date=init_date,
            lead_time=lead_time,
            isobar=isobar,
            spat_res=spat_res,
            area=area,
            fps=12,
            dpi=150,
            show_all_particles=False,
        )
