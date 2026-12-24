# Theory

This page derives every equation the simulator solves. Section numbers are cited in the source code.

1. [Setting and notation](#1-setting-and-notation)
2. [Spatial vectors](#2-spatial-vectors)
3. [Inverse dynamics: recursive Newton-Euler](#3-inverse-dynamics-recursive-newton-euler)
4. [Forward dynamics: mass matrix and articulated bodies](#4-forward-dynamics-mass-matrix-and-articulated-bodies)
5. [Time stepping](#5-time-stepping)
6. [Hamiltonian form and the implicit midpoint rule](#6-hamiltonian-form-and-the-implicit-midpoint-rule)
7. [Contact and friction](#7-contact-and-friction)
8. [Control](#8-control)
9. [Exact solutions used for validation](#9-exact-solutions-used-for-validation)
10. [References](#10-references)

## 1. Setting and notation

A robot is a tree of $n$ rigid links. Link $i$ hangs from its parent $\lambda(i) < i$ through one joint with coordinate $q_i$, an angle or a displacement. Its equation of motion is

```math
M(q)\,\ddot q + b(q,\dot q) = \tau ,
```

where $M$ is the joint-space mass matrix, $b$ collects Coriolis, centrifugal and gravity terms, and $\tau$ holds the generalised forces from motors, friction and contact.

This follows from the Lagrangian $L = T - V$ with kinetic energy

```math
T = \tfrac12\,\dot q^{\mathsf T} M(q)\,\dot q .
```

The Euler-Lagrange equations give

```math
b_i = \sum_{j,k}\left(\frac{\partial M_{ij}}{\partial q_k} - \frac12\frac{\partial M_{jk}}{\partial q_i}\right)\dot q_j\,\dot q_k + \frac{\partial V}{\partial q_i} .
```

Expanding this symbolically for six joints produces thousands of terms. The recursive algorithms below reach the same result with a cost proportional to $n$.

## 2. Spatial vectors

The velocity of a rigid body is fully described by its angular velocity $\omega$ and the velocity $v_O$ of the body-fixed point at the frame origin $O$. Force is described by the moment $n_O$ about $O$ and the resultant $f$. Stack each pair into a six-vector:

```math
\mathbf v = \begin{bmatrix}\omega\\ v_O\end{bmatrix},\qquad
\mathbf f = \begin{bmatrix}n_O\\ f\end{bmatrix},\qquad
\text{power} = \mathbf f\cdot\mathbf v .
```

**Change of frame.** Let the child frame have orientation $R$ (columns are the child axes in parent coordinates) and origin $p$. The velocity of the point at the new origin is $v_O + \omega\times p$, so with $E = R^{\mathsf T}$

```math
\mathbf v_{\text{child}} = X\,\mathbf v_{\text{parent}},\qquad
X = \begin{bmatrix}E & 0\\ -E\,[p]_\times & E\end{bmatrix}.
```

Power does not depend on the frame, so forces move the other way with the transpose:

```math
\mathbf f_{\text{parent}} = X^{\mathsf T}\,\mathbf f_{\text{child}} .
```

**Inertia.** For mass $m$, centre of mass $c$ and rotational inertia $I_c$ about $c$, the momentum is $\mathbf h = \mathbf I\,\mathbf v$ with

```math
\mathbf I = \begin{bmatrix} I_c + m\,[c]_\times[c]_\times^{\mathsf T} & m\,[c]_\times\\ m\,[c]_\times^{\mathsf T} & m\,\mathbf 1\end{bmatrix}.
```

The upper-left block is the parallel-axis theorem.

**Cross products.** A vector fixed in a frame moving with $\mathbf v$ changes at a rate given by

```math
\mathbf v\times = \begin{bmatrix}[\omega]_\times & 0\\ [v_O]_\times & [\omega]_\times\end{bmatrix}
\quad\text{(motion)},\qquad
\mathbf v\times^{*} = -(\mathbf v\times)^{\mathsf T}\quad\text{(force)}.
```

**Joints.** Joint $i$ allows motion along one constant direction $S_i$ in its own frame. For a unit axis $u$,

```math
S_i = \begin{bmatrix}u\\0\end{bmatrix}\ \text{(revolute)},\qquad
S_i = \begin{bmatrix}0\\u\end{bmatrix}\ \text{(prismatic)}.
```

## 3. Inverse dynamics: recursive Newton-Euler

*Given the motion, which torques produce it?*

Velocities and accelerations propagate outward from the base. Differentiating $\mathbf v_i = X_i\mathbf v_{\lambda(i)} + S_i\dot q_i$ gives

```math
\begin{aligned}
\mathbf v_i &= X_i\,\mathbf v_{\lambda(i)} + S_i\,\dot q_i ,\\
\mathbf a_i &= X_i\,\mathbf a_{\lambda(i)} + S_i\,\ddot q_i + \mathbf v_i\times S_i\,\dot q_i .
\end{aligned}
```

The Newton-Euler equation of link $i$ is the rate of change of its momentum:

```math
\mathbf f_i^{\text{net}} = \frac{d}{dt}(\mathbf I_i\mathbf v_i) = \mathbf I_i\,\mathbf a_i + \mathbf v_i\times^{*}\mathbf I_i\,\mathbf v_i .
```

Each joint must supply the net force on its own link and everything that link carries, so forces accumulate inward. The motor provides only the component along the free direction:

```math
\mathbf f_i = \mathbf f_i^{\text{net}} + \sum_{j:\,\lambda(j)=i} X_j^{\mathsf T}\,\mathbf f_j ,\qquad
\tau_i = S_i^{\mathsf T}\,\mathbf f_i .
```

**Gravity.** By the equivalence principle, a uniform field $g$ acts like a base that accelerates at $-g$. Setting $\mathbf a_0 = [0,\,-g]$ includes gravity with no additional terms.

## 4. Forward dynamics: mass matrix and articulated bodies

*Given the torques, how does the robot accelerate?*

### Mass matrix (composite rigid bodies)

Substituting $\mathbf v_k = \sum_j {}^kX_j S_j\dot q_j$ into $T = \tfrac12\sum_k \mathbf v_k^{\mathsf T}\mathbf I_k\mathbf v_k$ and collecting terms gives, for $j$ an ancestor of $i$ or $i$ itself,

```math
M_{ij} = S_i^{\mathsf T}\,\mathbf I_i^{c}\;{}^{i}X_j\,S_j ,\qquad
\mathbf I_i^{c} = \mathbf I_i + \sum_{k:\,\lambda(k)=i} X_k^{\mathsf T}\,\mathbf I_k^{c}\,X_k .
```

$\mathbf I_i^c$ is the inertia of everything outboard of joint $i$, frozen into one body. $M_{ij}=0$ when neither link carries the other.

One can now solve $M\ddot q = \tau - b$ at cost $O(n^3)$. The simulator uses this route only inside the midpoint rule, which needs $M$ itself.

### Articulated-body algorithm

The recursion below obtains $\ddot q$ at cost $O(n)$. The claim is that the force on link $i$ depends linearly on its acceleration, even though the joints beyond it are free to move:

```math
\mathbf f_i = \mathbf I_i^{A}\,\mathbf a_i + \mathbf p_i^{A} .
```

At a tip this holds with $\mathbf I^A_i = \mathbf I_i$ and $\mathbf p^A_i = \mathbf v_i\times^*\mathbf I_i\mathbf v_i$. For the inductive step, write $\mathbf a_i = \mathbf a_i' + S_i\ddot q_i$ with $\mathbf a_i' = X_i\mathbf a_{\lambda(i)} + \mathbf c_i$ and $\mathbf c_i = \mathbf v_i\times S_i\dot q_i$. Projecting on $S_i$ and using $S_i^{\mathsf T}\mathbf f_i = \tau_i$ gives the joint acceleration

```math
\ddot q_i = \frac{u_i - U_i^{\mathsf T}\mathbf a_i'}{D_i},\qquad
U_i = \mathbf I_i^{A}S_i,\quad D_i = S_i^{\mathsf T}U_i,\quad u_i = \tau_i - S_i^{\mathsf T}\mathbf p_i^{A} .
```

Substituting back, the force passed to the parent is again linear in the parent's acceleration, so the parent's articulated inertia and bias are

```math
\begin{aligned}
\mathbf I_{\lambda}^{A} &\mathrel{+}= X_i^{\mathsf T}\left(\mathbf I_i^{A} - \frac{U_iU_i^{\mathsf T}}{D_i}\right)X_i ,\\
\mathbf p_{\lambda}^{A} &\mathrel{+}= X_i^{\mathsf T}\left(\mathbf p_i^{A} + \left(\mathbf I_i^{A} - \frac{U_iU_i^{\mathsf T}}{D_i}\right)\mathbf c_i + \frac{U_i\,u_i}{D_i}\right).
\end{aligned}
```

The subtraction has a direct meaning: inertia along the free direction of a joint is not felt by the parent. The algorithm makes three passes: velocities outward, articulated inertias inward, accelerations outward. It fails only if $D_i\le 0$, which means joint $i$ moves no mass. The code reports that case.

## 5. Time stepping

With $a(q,v) = M^{-1}(\tau - b)$, the first three methods integrate $\dot q = v,\ \dot v = a(q,v)$.

| Method | Update | Order |
|---|---|---|
| Explicit Euler | $q_1 = q_0 + h v_0,\quad v_1 = v_0 + h\,a(q_0,v_0)$ | 1 |
| Semi-implicit Euler | $v_1 = v_0 + h\,a(q_0,v_0),\quad q_1 = q_0 + h v_1$ | 1 |
| Runge-Kutta (RK4) | four evaluations of $a$ per step | 4 |

### Why semi-implicit Euler does not conserve energy here

It is often called symplectic Euler and credited with good long-term energy behaviour. That holds for a constant mass matrix. For a robot arm it does not, and this can be seen from phase-space volume. Liouville's theorem says the exact flow preserves $dq\,dp$. Because $p = M(q)v$, that volume is

```math
dq\,dp = \det M(q)\;dq\,dv .
```

The numerical step changes $dq\,dv$ by the factor

```math
\det\frac{\partial(q_1,v_1)}{\partial(q_0,v_0)} = \det\left(\mathbf 1 + h\,\frac{\partial a}{\partial v}\right).
```

For constant $M$ and velocity-independent forces, $\partial a/\partial v = 0$ and the volume is preserved. For an arm, $a$ contains the Coriolis terms, quadratic in $v$. They are evaluated at the old velocity, and in general the factor does not match the change of $\det M$. Matching volume is necessary for a symplectic map, so this scheme is not one. The [energy benchmark](figures/energy_drift.png) shows the consequence.

## 6. Hamiltonian form and the implicit midpoint rule

Use the canonical momentum $p = \partial L/\partial\dot q = M(q)\dot q$ and

```math
H(q,p) = \tfrac12\,p^{\mathsf T}M(q)^{-1}p + V(q),\qquad
\dot q = \frac{\partial H}{\partial p} = M^{-1}p,\qquad
\dot p = -\frac{\partial H}{\partial q} + \tau .
```

### The force without differentiating the mass matrix

A standard identity of the Legendre transform is $-\partial H/\partial q|_p = \partial L/\partial q|_v$. The right side can be found by a physical argument.

Let $\mathbf h_i$ be the momentum of the whole subtree carried by joint $i$, and $\mathbf w_i$ its weight, both in frame $i$. Vary $q_i$ by $\delta q_i$ with all joint rates held fixed. Every link in the subtree is displaced rigidly along $S_i$. Seen from inside the subtree, the only thing that changes is the incoming velocity of the parent, by

```math
\delta\mathbf v = -(S_i\times\mathbf v_{\lambda(i)})\,\delta q_i = (\mathbf v_{\lambda(i)}\times S_i)\,\delta q_i .
```

The kinetic energy changes by $\mathbf h_i\cdot\delta\mathbf v$ and the potential energy by $-\mathbf w_i\cdot S_i\,\delta q_i$. Since $S_i\times S_i = 0$, the parent velocity may be replaced by $\mathbf v_i$:

```math
p_i = S_i\cdot\mathbf h_i ,\qquad
-\frac{\partial H}{\partial q_i} = (\mathbf v_i\times S_i)\cdot\mathbf h_i + S_i\cdot\mathbf w_i .
```

Both come from a single outward and inward pass, in $O(n)$. The tests compare them with numerical derivatives of $L$.

### The scheme

With $z = (q,p)$ and the canonical matrix $J$, Hamilton's equations read $\dot z = J\nabla H(z)$. The implicit midpoint rule is

```math
z_1 = z_0 + h\,J\,\nabla H\!\left(\frac{z_0+z_1}{2}\right).
```

**It is symplectic.** Let $A$ be the symmetric Hessian of $H$ at the midpoint. Differentiating the rule gives

```math
\left(\mathbf 1 - \tfrac h2 JA\right)dz_1 = \left(\mathbf 1 + \tfrac h2 JA\right)dz_0 .
```

So $dz_1/dz_0$ is the Cayley transform of the Hamiltonian matrix $\tfrac h2 JA$, and such a transform always satisfies

```math
\left(\frac{\partial z_1}{\partial z_0}\right)^{\mathsf T} J\left(\frac{\partial z_1}{\partial z_0}\right) = J .
```

Backward error analysis then shows that the method follows a nearby modified Hamiltonian $\tilde H = H + O(h^2)$ very closely, over times exponentially long in $1/h$. The energy error therefore oscillates instead of accumulating.

**It conserves momentum about the gravity axis exactly.** If joint 1 turns about the vertical, its force is $(\mathbf v_1\times S_1)\cdot\mathbf h_1 + S_1\cdot\mathbf w_1 = 0$, because $\mathbf v_1\parallel S_1$ and gravity has no moment about a vertical axis. Then $p_1$ receives no update at any step size.

**Solving it.** The unknown is the midpoint velocity $v_m$, found by fixed-point iteration:

```math
v_m \leftarrow M(q_m)^{-1}\left[p_0 + \tfrac h2\left(-\frac{\partial H}{\partial q}(q_m,v_m) + \tau\right)\right],\qquad q_m = q_0 + \tfrac h2 v_m .
```

The iteration contracts at a rate proportional to $h$. It stops converging for steps that are large compared with the fastest motion, and the code then raises an error.

## 7. Contact and friction

The tool is a point that may touch a horizontal plane. Let $d$ be the penetration depth. The normal force follows Hunt and Crossley:

```math
N = \max\!\left(0,\; k\,d\,(1 + c\,\dot d)\right)\quad\text{for } d>0 .
```

A plain spring and dashpot, $kd + \gamma\dot d$, would jump to a finite force at first touch. Multiplying the damping by $d$ removes the jump.

Friction is Coulomb's law with the discontinuity at zero velocity smoothed over a width $s$:

```math
f_t = -\mu N\,\frac{v_t}{\sqrt{|v_t|^2 + s^2}} .
```

This force always obeys $|f_t|\le\mu N$ and always removes energy. It has a cost: a pushed object creeps slowly instead of sticking. Making $s$ small makes the problem stiff. Near rest, a mass $m$ decays at rate $\mu N/(ms)$, and RK4 is stable only if

```math
h \lesssim \frac{2.8\,m\,s}{\mu N} .
```

The contact force enters the equation of motion through the Jacobian of the tool point, which follows from equating power, $f\cdot J\dot q = \tau_c\cdot\dot q$:

```math
\tau_c = J(q)^{\mathsf T} f .
```

## 8. Control

**Computed torque.** With tracking error $e = q_d - q$ and a model $\hat M,\hat b$ of the robot, apply

```math
\tau = \hat M(q)\left(\ddot q_d + 2\omega\dot e + \omega^2 e\right) + \hat b(q,\dot q).
```

Substituting into the equation of motion gives

```math
\ddot e + 2\omega\dot e + \omega^2 e = \hat M^{-1}\left[(M-\hat M)\,\ddot q + (b - \hat b)\right].
```

For a perfect model the right side vanishes and the error decays as a critically damped oscillator, $e = (e_0 + (\dot e_0 + \omega e_0)t)\,e^{-\omega t}$. The tests check this law. An unknown payload leaves a residual, and at rest the error settles at $\hat M^{-1}(g-\hat g)/\omega^2$, where $g$ and $\hat g$ are the true and assumed gravity torques.

**PD with gravity compensation** is the simpler baseline: $\tau = K_p e + K_d\dot e + \hat g(q)$. It ignores inertial coupling, so it has a tracking error even with a perfect model.

## 9. Exact solutions used for validation

**Pendulum of any amplitude.** Energy conservation for release from rest at $\theta_0$, with $k = \sin(\theta_0/2)$, leads to

```math
\sin\frac{\theta(t)}{2} = k\,\operatorname{sn}\!\left(K(k) + \sqrt{g/\ell}\;t,\;k\right),\qquad
\text{period} = 4\sqrt{\ell/g}\;K(k),
```

where $K$ is the complete elliptic integral of the first kind.

**Double pendulum, small oscillations.** For equal masses and lengths, the linearised equations in absolute angles have

```math
\omega_\mp^2 = \frac g\ell\left(2\mp\sqrt2\right),\qquad \frac{\theta_2}{\theta_1} = \pm\sqrt2 .
```

**Heavy symmetric top.** A top with moments $I_1$ (about the fixed point) and $I_3$ (axial) can precess at constant tilt $\theta$ and rate $\Omega$ if

```math
I_1\cos\theta\;\Omega^2 - I_3\,\omega_3\,\Omega + mg\ell = 0 ,
```

with $\omega_3$ the conserved spin component along the axis. The slow root is the familiar gyroscope precession. This tests three-dimensional gyroscopic terms that planar pendulums never exercise.

**Rebound from a Hunt-Crossley surface.** Without gravity, let $v=\dot d$. Then $m\,v\,dv = -k\,d\,(1+cv)\,dd$. Separating variables and integrating over the whole contact, where $\int d\;dd = 0$ because $d$ starts and ends at zero, gives

```math
G(v_{\text{in}}) = G(-v_{\text{out}}),\qquad G(v) = \frac vc - \frac{\ln(1+cv)}{c^2} .
```

The rebound speed depends on neither the mass nor the stiffness. To first order $v_{\text{out}}/v_{\text{in}} \approx 1 - \tfrac23 c\,v_{\text{in}}$.

**Sliding block.** Under the smoothed friction law the stopping distance is

```math
\int_0^{v_0}\frac{\sqrt{v^2+s^2}}{\mu g}\,dv = \frac{1}{2\mu g}\left[v_0\sqrt{v_0^2+s^2} + s^2\operatorname{arsinh}\frac{v_0}{s}\right]\;\longrightarrow\;\frac{v_0^2}{2\mu g}\quad (s\to0).
```

## 10. References

- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008. Spatial notation and the three dynamics algorithms.
- J. Y. S. Luh, M. W. Walker, R. P. C. Paul, "On-line computational scheme for mechanical manipulators", *J. Dyn. Sys. Meas. Control* 102, 1980. Recursive Newton-Euler.
- M. W. Walker, D. E. Orin, "Efficient dynamic computer simulation of robotic mechanisms", *J. Dyn. Sys. Meas. Control* 104, 1982. Composite rigid bodies.
- K. H. Hunt, F. R. E. Crossley, "Coefficient of restitution interpreted as damping in vibroimpact", *J. Appl. Mech.* 42, 1975. Contact law.
- E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer, 2006. Symplectic methods and backward error analysis.
- H. Goldstein, C. Poole, J. Safko, *Classical Mechanics*, 3rd ed., 2002. Hamiltonian mechanics and the heavy top.
