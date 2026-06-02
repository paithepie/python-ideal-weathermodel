import numpy as np

KINEMATIC_VISCOSITY = 1.4086 * 1e-5          # er.nu_air
N_PRESSURE_POISSON_ITERATIONS = 100

def central_difference_x(f, element_length):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1, 1:-1] = (
        f[2:, 1:-1, 1:-1]
        -
        f[0:-2, 1:-1, 1:-1]
    ) / (
        2 * element_length
    )
    return diff

def central_difference_y(f, element_length):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1, 1:-1] = (
        f[1:-1, 2:, 1:-1]
        -
        f[1:-1, 0:-2, 1:-1]
    ) / (
        2 * element_length
    )
    return diff

def central_difference_z(f, element_length):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1, 1:-1] = (
        f[1:-1, 1:-1, 2:]
        -
        f[1:-1, 1:-1, 0:-2]
    ) / (
        2 * element_length
    )
    return diff

def laplace(f, dx, dy, dz):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1, 1:-1] = (
        (f[2:, 1:-1, 1:-1] - 2 * f[1:-1, 1:-1, 1:-1] + f[ :-2, 1:-1, 1:-1]) / dx**2
        +
        (f[1:-1, 2:, 1:-1] - 2 * f[1:-1, 1:-1, 1:-1] + f[1:-1,  :-2, 1:-1]) / dy**2
        +
        (f[1:-1, 1:-1, 2:] - 2 * f[1:-1, 1:-1, 1:-1] + f[1:-1, 1:-1,  :-2]) / dz**2
    )
    return diff


#===============================================================
# Prognostic equation
#===============================================================

def prognostic_eq(moment_prev, u_prev, w_prev, dx, dz, dt):
    d_moment_prev__d_x = central_difference_x(moment_prev, dx)
    d_moment_prev__d_z = central_difference_z(moment_prev, dz)
    laplace__moment_prev = laplace(moment_prev, dx, dz)

    moment_next = (
        moment_prev
        +
        dt * (
            -
            (
                u_prev * d_moment_prev__d_x
                +
                w_prev * d_moment_prev__d_z
            )
            # +
            # KINEMATIC_VISCOSITY * laplace__moment_prev
        )
    )

    # boundary 
    moment_next[ 0, :] = moment_prev[ 0, :]
    moment_next[-1, :] = moment_prev[-1, :] 
    moment_next[ :, 0] = moment_prev[ :, 0]
    moment_next[ :,-1] = moment_prev[ :,-1]
    
    return moment_next


def momentum_advected_3D(u_prev, v_prev, w_prev, dx, dy, dz, dt, p_prev, rho, Buoyancy):
    
    d_u_prev__d_x = central_difference_x(u_prev, dx)
    d_u_prev__d_y = central_difference_y(u_prev, dy)
    d_u_prev__d_z = central_difference_z(u_prev, dz)
    d_v_prev__d_x = central_difference_x(v_prev, dx)
    d_v_prev__d_y = central_difference_y(v_prev, dy)
    d_v_prev__d_z = central_difference_z(v_prev, dz)    
    d_w_prev__d_x = central_difference_x(w_prev, dx)
    d_w_prev__d_y = central_difference_y(w_prev, dy)
    d_w_prev__d_z = central_difference_z(w_prev, dz)
    
    laplace__u_prev = laplace(u_prev, dx, dy, dz)
    laplace__v_prev = laplace(v_prev, dx, dy, dz)
    laplace__w_prev = laplace(w_prev, dx, dy, dz)
    
    # Perform a tentative step by solving the momentum equation without the
    # pressure gradient
    u_tent = (
        u_prev
        +
        dt * (
            -
            (
                u_prev * d_u_prev__d_x
                +
                v_prev * d_u_prev__d_y
                +
                w_prev * d_u_prev__d_z
            )
            +
            KINEMATIC_VISCOSITY * laplace__u_prev
        )
    )
    v_tent = (
        v_prev
        +
        dt * (
            -
            (
                u_prev * d_v_prev__d_x
                +
                v_prev * d_v_prev__d_y
                +
                w_prev * d_v_prev__d_z
                
            )
            +
            KINEMATIC_VISCOSITY * laplace__v_prev
        )
    )   
    w_tent = (
        w_prev
        +
        dt * (
            -
            (
                u_prev * d_w_prev__d_x
                +
                v_prev * d_w_prev__d_y
                +
                w_prev * d_w_prev__d_z
            )
            +
            KINEMATIC_VISCOSITY * laplace__w_prev
            +
            dt * Buoyancy  # Adds hydrostatic upward force
        )
    )
    # Velocity Boundary Conditions: Homogeneous Dirichlet BC everywhere
    # except for the horizontal velocity at the top, which is prescribed
    u_tent[0, :, :]  = u_prev[0, :, :]
    u_tent[-1, :, :] = u_prev[-1, :, :]
    u_tent[:, 0, :]  = u_prev[:, 0, :]
    u_tent[:, -1, :] = u_prev[:, -1, :]
    u_tent[:, :, 0]  = u_prev[:, :, 0]
    u_tent[:, :, -1] = u_prev[:, :, -1]
    
    v_tent[0, :, :]  = v_prev[0, :, :]
    v_tent[-1, :, :] = v_prev[-1, :, :]
    v_tent[:, 0, :]  = v_prev[:, 0, :]
    v_tent[:, -1, :] = v_prev[:, -1, :]
    v_tent[:, :, 0]  = v_prev[:, :, 0]
    v_tent[:, :, -1] = v_prev[:, :, -1]
    
    w_tent[0, :, :]  = w_prev[0, :, :]
    w_tent[-1, :, :] = w_prev[-1, :, :]
    w_tent[:, 0, :]  = w_prev[:, 0, :]
    w_tent[:, -1, :] = w_prev[:, -1, :]
    w_tent[:, :, 0]  = w_prev[:, :, 0]
    w_tent[:, :, -1] = w_prev[:, :, -1]

    d_u_tent__d_x = central_difference_x(u_tent, dx)
    d_v_tent__d_y = central_difference_y(v_tent, dy)
    d_w_tent__d_z = central_difference_z(w_tent, dz)

    # Compute a pressure correction by solving the pressure-poisson equation
    rhs = (
        rho / dt
        *
        (
            d_u_tent__d_x
            +
            d_v_tent__d_y
            +
            d_w_tent__d_z 
        )
    )

    inv_denom = 1.0 / (2.0 * (1/dx**2 + 1/dy**2 + 1/dz**2))  
    for _ in range(N_PRESSURE_POISSON_ITERATIONS):
        p_next = np.zeros_like(p_prev)
        p_next[1:-1, 1:-1, 1:-1] = inv_denom * (
            (p_prev[0:-2, 1:-1, 1:-1] + p_prev[2:, 1:-1, 1:-1]) / dx**2
            +
            (p_prev[1:-1, 0:-2, 1:-1] + p_prev[1:-1, 2:, 1:-1]) / dy**2
            +
            (p_prev[1:-1, 1:-1, 0:-2] + p_prev[1:-1, 1:-1, 2:]) / dz**2
            -
            rhs[1:-1, 1:-1, 1:-1]
        )

        # Homogeneous Neumann boundary conditions (copy from neighbor)
       
        p_next[ 0,  :,  :] = p_next[ 1,  :,  :] # left
        p_next[-1,  :,  :] = p_next[-2,  :,  :] # right
        p_next[ :,  0,  :] = p_next[ :,  1,  :] # front
        p_next[ :, -1,  :] = p_next[ :, -2,  :] # back
        p_next[ :,  :,  0] = p_next[ :,  :,  1] # bottom
        p_next[ :,  :, -1] = p_next[ :,  :, -2] # top

        p_prev = p_next

    d_p_next__d_x = central_difference_x(p_next, dx)
    d_p_next__d_y = central_difference_y(p_next, dy)
    d_p_next__d_z = central_difference_z(p_next, dz)

    # Correct the velocities such that the fluid stays incompressible
    u_next = np.zeros_like(u_tent)
    v_next = np.zeros_like(v_tent)
    w_next = np.zeros_like(w_tent)

    u_next[1:-1, 1:-1, 1:-1] = (
        u_tent[1:-1, 1:-1, 1:-1]
        -
        dt / rho[1:-1, 1:-1, 1:-1]
        *
        d_p_next__d_x[1:-1, 1:-1, 1:-1]
    )
    v_next[1:-1, 1:-1, 1:-1] = (
        v_tent[1:-1, 1:-1, 1:-1]
        -
        dt / rho[1:-1, 1:-1, 1:-1] 
        *
        d_p_next__d_y[1:-1, 1:-1, 1:-1]
    )
    w_next[1:-1, 1:-1, 1:-1] = (
        w_tent[1:-1, 1:-1, 1:-1]
        -
        dt / rho[1:-1, 1:-1, 1:-1]
        *
        d_p_next__d_z[1:-1, 1:-1, 1:-1]
        
    )
    # Velocity Boundary Conditions: prescribed everywhere
    u_next[0, :, :]  = u_prev[0, :, :]
    u_next[-1, :, :] = u_prev[-1, :, :]
    u_next[:, 0, :]  = u_prev[:, 0, :]
    u_next[:, -1, :] = u_prev[:, -1, :]
    u_next[:, :, 0]  = u_prev[:, :, 0]
    u_next[:, :, -1] = u_prev[:, :, -1]
    
    v_next[0, :, :]  = v_tent[0, :, :]
    v_next[-1, :, :] = v_tent[-1, :, :]
    v_next[:, 0, :]  = v_tent[:, 0, :]
    v_next[:, -1, :] = v_tent[:, -1, :]
    v_next[:, :, 0]  = v_tent[:, :, 0]
    v_next[:, :, -1] = v_tent[:, :, -1]
    
    w_next[0, :, :]  = w_tent[0, :, :]
    w_next[-1, :, :] = w_tent[-1, :, :]
    w_next[:, 0, :]  = w_tent[:, 0, :]
    w_next[:, -1, :] = w_tent[:, -1, :]
    w_next[:, :, 0]  = w_tent[:, :, 0]
    w_next[:, :, -1] = w_tent[:, :, -1]
    
    return u_next, v_next, w_next, p_next


#===============================================================
# Solve equation using the upwind scheme
#===============================================================

def upwind_advection_F(Moment, vx, vy, vz, dx, dy, dz, dt):     # remember to take care of boundary after

    ax_p = np.maximum(vx, 0)
    ax_n = np.minimum(vx, 0)
    
    moment_x_advected_pos = np.zeros_like(Moment)
    moment_x_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 1:-1, 1:-1]
            - 
            Moment[0:-2, 1:-1, 1:-1]
        )
        /
        dx
    )
    moment_x_advected_neg = np.zeros_like(Moment)
    moment_x_advected_neg[1:-1, 1:-1, 1:-1] = (
        (Moment[2:, 1:-1, 1:-1] - Moment[1:-1, 1:-1, 1:-1])
        /
        dx
    )
    moment_x_advected = np.zeros_like(Moment)
    moment_x_advected = (
        Moment
        -
        dt
        *
        (
            ax_p*moment_x_advected_pos
            +
            ax_n*moment_x_advected_neg
        )
    )

    moment_x_advected[0, :, :], moment_x_advected[-1, :, :] = Moment[0, :, :], Moment[-1, :, :]
    moment_x_advected[:, 0, :], moment_x_advected[:, -1, :] = Moment[:, 0, :], Moment[:, -1, :]
    moment_x_advected[:, :, 0], moment_x_advected[:, :, -1] = Moment[:, :, 0], Moment[:, :, -1]
    # advect in y
    ay_p = np.maximum(vy, 0)
    ay_n = np.minimum(vy, 0)
    
    moment_y_advected_pos = np.zeros_like(Moment)
    moment_y_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            moment_x_advected[1:-1, 1:-1, 1:-1] 
            -
            moment_x_advected[1:-1, 0:-2, 1:-1]
        )
        /
        dy
    )
    moment_y_advected_neg = np.zeros_like(Moment)
    moment_y_advected_neg[1:-1, 1:-1, 1:-1] = (
        (
            moment_x_advected[1:-1, 2:, 1:-1] 
            -
            moment_x_advected[1:-1, 1:-1, 1:-1]
        )
        /
        dy
    )
    moment_y_advected = (
        moment_x_advected
        -
        dt
        *
        (
            ay_p*moment_y_advected_pos
            +
            ay_n*moment_y_advected_neg
        )
    )
    moment_y_advected[0, :, :], moment_y_advected[-1, :, :] = Moment[0, :, :], Moment[-1, :, :]
    moment_y_advected[:, 0, :], moment_y_advected[:, -1, :] = Moment[:, 0, :], Moment[:, -1, :]
    moment_y_advected[:, :, 0], moment_y_advected[:, :, -1] = Moment[:, :, 0], Moment[:, :, -1] 
    # advect in z 
    az_p = np.maximum(vz, 0)
    az_n = np.minimum(vz, 0)
    
    moment_z_advected_pos = np.zeros_like(Moment)
    moment_z_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            moment_y_advected[1:-1, 1:-1, 1:-1] 
            -
            moment_y_advected[1:-1, 1:-1, 0:-2]
        )
        /
        dz
    )
    moment_z_advected_neg = np.zeros_like(Moment)
    moment_z_advected_neg[1:-1, 1:-1, 1:-1] = (
        (
            moment_y_advected[1:-1, 1:-1, 2:] 
            -
            moment_y_advected[1:-1, 1:-1, 1:-1]
        )
        /
        dz
    )
    moment_advected = np.zeros_like(Moment)
    moment_advected = (
        moment_y_advected
        -
        dt
        *
        (
            az_p*moment_z_advected_pos
            +
            az_n*moment_z_advected_neg 
        )
    )
    
    moment_advected[0, :, :], moment_advected[-1, :, :] = Moment[0, :, :], Moment[-1, :, :]
    moment_advected[:, 0, :], moment_advected[:, -1, :] = Moment[:, 0, :], Moment[:, -1, :]
    moment_advected[:, :, 0], moment_advected[:, :, -1] = Moment[:, :, 0], Moment[:, :, -1] 
    
    return moment_advected

def upwind_advection_AAO_F(Moment, vx, vy, vz, dx, dy, dz, dt):     # remember to take care of boundary after
    # AAO: all at once
    
    ax_p = np.maximum(vx, 0)
    ax_n = np.minimum(vx, 0)
    ay_p = np.maximum(vy, 0)
    ay_n = np.minimum(vy, 0)
    az_p = np.maximum(vz, 0)
    az_n = np.minimum(vz, 0)

    # defining positive and negative advection direction for xyz
    moment_x_advected_pos = np.zeros_like(Moment)
    moment_x_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 1:-1, 1:-1]
            - 
            Moment[0:-2, 1:-1, 1:-1]
        )
        /
        dx
    )
    moment_x_advected_neg = np.zeros_like(Moment)
    moment_x_advected_neg[1:-1, 1:-1, 1:-1] = (
        (
            Moment[2:, 1:-1, 1:-1] 
            - 
            Moment[1:-1, 1:-1, 1:-1]
        )
        /
        dx
    )
    # y
    moment_y_advected_pos = np.zeros_like(Moment)
    moment_y_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 1:-1, 1:-1] 
            -
            Moment[1:-1, 0:-2, 1:-1]
        )
        /
        dy
    )
    moment_y_advected_neg = np.zeros_like(Moment)
    moment_y_advected_neg[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 2:, 1:-1] 
            -
            Moment[1:-1, 1:-1, 1:-1]
        )
        /
        dy
    )
    # z
    moment_z_advected_pos = np.zeros_like(Moment)
    moment_z_advected_pos[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 1:-1, 1:-1] 
            -
            Moment[1:-1, 1:-1, 0:-2]
        )
        /
        dz
    )
    moment_z_advected_neg = np.zeros_like(Moment)
    moment_z_advected_neg[1:-1, 1:-1, 1:-1] = (
        (
            Moment[1:-1, 1:-1, 2:  ] 
            -
            Moment[1:-1, 1:-1, 1:-1]
        )
        /
        dz
    )
    
    # Advection of the given moment
    moment_advected = np.zeros_like(Moment)
    moment_advected = (
        Moment
        -
        dt
        *
        (
            ax_p*moment_x_advected_pos
            +
            ax_n*moment_x_advected_neg
            +
            ay_p*moment_y_advected_pos
            +
            ay_n*moment_y_advected_neg
            +
            az_p*moment_z_advected_pos
            +
            az_n*moment_z_advected_neg 
        )
        # no diffusion term.
    )
    # boundary condtion: constant everywhere
    moment_advected[0, :, :], moment_advected[-1, :, :] = Moment[0, :, :], Moment[-1, :, :]
    moment_advected[:, 0, :], moment_advected[:, -1, :] = Moment[:, 0, :], Moment[:, -1, :]
    moment_advected[:, :, 0], moment_advected[:, :, -1] = Moment[:, :, 0], Moment[:, :, -1] 
    
    return moment_advected