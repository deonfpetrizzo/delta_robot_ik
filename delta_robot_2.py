import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D


# Model parameters
a = 0.5
b = 1.0
R = 0.6
r = 0.2
phi = np.array([0, 2*np.pi/3, 4*np.pi/3])


# Set scale of all axes equal so the visualization is consistent 
def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    plot_radius = 0.5*max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


# Clamp input to arccos(.) so singularities are avoided
# def safe_acos(x):
#     return np.arccos(np.clip(x, -1.0, 1.0))


# Solve inverse kinematics
def inverse_kinematics(P):
    Px, Py, Pz = P

    theta1 = []
    theta2 = []
    theta3 = []

    for i in range(3):
        dx = Px*np.cos(phi[i]) - Py*np.sin(phi[i]) + r - R
        dy = Px*np.sin(phi[i]) + Py*np.cos(phi[i])
        dz = Pz

        # Solve for theta_i,3 
        val_3 = dy / b
        if abs(val_3) > 1.0:
            raise ValueError(f"Target out of reach (theta_3) for arm {i}")
        th3 = np.arccos(val_3)
        
        # Solve for theta_i,2
        num = dx**2 + dz**2 - a**2 - b**2 * np.sin(th3)**2
        den = 2 * a * b * np.sin(th3)
        val_2 = num / den
        if abs(val_2) > 1.0:
            raise ValueError(f"Target out of reach (theta_2) for arm {i}")
        th2 = np.arccos(val_2)
        
        # Solve for theta_i,1 using the tangent half-angle substitution (q)
        F = a + b * np.sin(th3) * np.cos(th2)
        G = -b * np.sin(th3) * np.sin(th2)
        
        A_q = F + dx
        B_q = -2 * G
        C_q = dx - F
        
        discriminant = B_q**2 - 4 * A_q * C_q
        if discriminant < 0:
            raise ValueError(f"Target out of reach (theta_1) for arm {i}")
                
        # Two solutions exist for the upper arm angle
        q_plus = (-B_q + np.sqrt(discriminant)) / (2 * A_q)
        q_minus = (-B_q - np.sqrt(discriminant)) / (2 * A_q)
        
        th1_plus = 2 * np.arctan(q_plus)
        th1_minus = 2 * np.arctan(q_minus)
        
        # Select the root corresponding to the standard "elbow-out" configuration
        th1 = min(th1_plus, th1_minus)

        theta1.append(th1)
        theta2.append(th2)
        theta3.append(th3)

    return np.array(theta1), np.array(theta2), np.array(theta3)


# Get link coordinates for visualization
def compute_links(P, theta1):
    Px, Py, Pz = P

    A = []
    B = []
    C = []

    for i in range(3):
        Ai = np.array([
            R*np.cos(phi[i]),
            R*np.sin(phi[i]),
            0
        ])

        Bi = Ai + np.array([
            a*np.cos(theta1[i])*np.cos(phi[i]),
            a*np.cos(theta1[i])*np.sin(phi[i]),
            a*np.sin(theta1[i])
        ])

        Ci = np.array([
            Px + r*np.cos(phi[i]),
            Py + r*np.sin(phi[i]),
            Pz
        ])

        A.append(Ai)
        B.append(Bi)
        C.append(Ci)

    return np.array(A), np.array(B), np.array(C)


# Set initial pose
P = np.array([0.0, 0.0, -0.8])
theta1, theta2, theta3 = inverse_kinematics(P)


# Plot setup
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')

plt.subplots_adjust(bottom=0.25)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_xlim(-1.5,1.5)
ax.set_ylim(-1.5,1.5)
ax.set_zlim(-1.5,0.5)

set_axes_equal(ax)


# Draw robot
lines_upper = []
lines_lower = []

A,B,C = compute_links(P,theta1)
for i in range(3):
    line1, = ax.plot(
        [A[i,0],B[i,0]],
        [A[i,1],B[i,1]],
        [A[i,2],B[i,2]],
        linewidth=1,
        color='blue'
    )
    line2, = ax.plot(
        [B[i,0],C[i,0]],
        [B[i,1],C[i,1]],
        [B[i,2],C[i,2]],
        linewidth=1,
        color='red'
    )
    lines_upper.append(line1)
    lines_lower.append(line2)


# base triangle
base = np.array([[R*np.cos(p),R*np.sin(p),0] for p in phi])
base = np.vstack((base,base[0]))

ax.plot(base[:,0],base[:,1],base[:,2],
        linewidth=1.5,color='grey')


# platform triangle
plat = np.array([[P[0]+r*np.cos(p),
                  P[1]+r*np.sin(p),
                  P[2]] for p in phi])

plat = np.vstack((plat,plat[0]))

platform_line, = ax.plot(
    plat[:,0],plat[:,1],plat[:,2],
    linewidth=1.5,color='black'
)

# End effector (P)
end_point = ax.scatter(
    P[0],P[1],P[2],
    s=50,color='green'
)


# Setup sliders
ax_x = plt.axes([0.2,0.15,0.6,0.03])
ax_y = plt.axes([0.2,0.10,0.6,0.03])
ax_z = plt.axes([0.2,0.05,0.6,0.03])

sx = Slider(ax_x,"X",-0.5,0.5,valinit=P[0])
sy = Slider(ax_y,"Y",-0.5,0.5,valinit=P[1])
sz = Slider(ax_z,"Z",-1.2,-0.3,valinit=P[2])


# Update robot configuration based on slider input
def update(val):
    Px = sx.val
    Py = sy.val
    Pz = sz.val

    P = np.array([Px,Py,Pz])

    try:
        theta1,theta2,theta3 = inverse_kinematics(P)
        A,B,C = compute_links(P,theta1)

        for i in range(3):
            lines_upper[i].set_data(
                [A[i,0],B[i,0]],
                [A[i,1],B[i,1]]
            )
            lines_upper[i].set_3d_properties(
                [A[i,2],B[i,2]]
            )
            lines_lower[i].set_data(
                [B[i,0],C[i,0]],
                [B[i,1],C[i,1]]
            )
            lines_lower[i].set_3d_properties(
                [B[i,2],C[i,2]]
            )

        plat = np.array([
            [Px+r*np.cos(p),
             Py+r*np.sin(p),
             Pz] for p in phi
        ])
        plat = np.vstack((plat,plat[0]))

        platform_line.set_data(plat[:,0],plat[:,1])
        platform_line.set_3d_properties(plat[:,2])

        end_point._offsets3d = ([Px],[Py],[Pz])

        set_axes_equal(ax)

    except:
        pass

    fig.canvas.draw_idle()


sx.on_changed(update)
sy.on_changed(update)
sz.on_changed(update)

plt.show()