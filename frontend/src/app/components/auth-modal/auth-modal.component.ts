import { Component, EventEmitter, Output, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { AuthService } from '../../core/services/auth.service';
import { LoginRequest, RegisterRequest } from '../../core/models/api.models';

@Component({
  selector: 'app-auth-modal',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-fade-in">
      <div class="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-md shadow-2xl overflow-hidden flex flex-col">
        <!-- Modal Header -->
        <div class="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
          <div class="flex items-center space-x-2.5">
            <div class="w-8 h-8 rounded-lg bg-indigo-600/30 text-indigo-400 flex items-center justify-center">
              <i class="fa-solid fa-shield-halved"></i>
            </div>
            <h3 class="text-base font-bold text-slate-100">
              {{ authService.isAuthenticated() ? 'User Profile' : (mode() === 'login' ? 'Sign In' : 'Create Account') }}
            </h3>
          </div>
          <button
            (click)="onClose.emit()"
            class="text-slate-400 hover:text-slate-200 transition p-1.5 rounded-lg hover:bg-slate-800"
          >
            <i class="fa-solid fa-xmark text-lg"></i>
          </button>
        </div>

        <!-- Content Area -->
        <div class="p-6">
          <!-- Notification Alert -->
          @if (errorMessage()) {
            <div class="mb-4 p-3 rounded-xl bg-rose-950/60 border border-rose-800 text-rose-300 text-xs flex items-center space-x-2">
              <i class="fa-solid fa-circle-exclamation shrink-0"></i>
              <span>{{ errorMessage() }}</span>
            </div>
          }
          @if (successMessage()) {
            <div class="mb-4 p-3 rounded-xl bg-emerald-950/60 border border-emerald-800 text-emerald-300 text-xs flex items-center space-x-2">
              <i class="fa-solid fa-circle-check shrink-0"></i>
              <span>{{ successMessage() }}</span>
            </div>
          }

          <!-- View 1: Authenticated User Profile -->
          @if (authService.isAuthenticated()) {
            <div class="space-y-4">
              <div class="flex items-center space-x-3 p-4 bg-slate-800/60 rounded-xl border border-slate-700/60">
                <div class="w-12 h-12 rounded-xl bg-gradient-to-tr from-indigo-500 to-cyan-400 flex items-center justify-center text-white text-xl shadow">
                  <i class="fa-solid fa-user"></i>
                </div>
                <div>
                  <h4 class="font-bold text-slate-100">{{ authService.currentUser()?.full_name || authService.currentUser()?.username }}</h4>
                  <p class="text-xs text-indigo-400 font-mono">&#64;{{ authService.currentUser()?.username }}</p>
                </div>
              </div>

              <div class="space-y-2.5 text-xs">
                <div class="flex justify-between py-1.5 border-b border-slate-800 text-slate-300">
                  <span class="text-slate-400">User ID</span>
                  <span class="font-mono text-cyan-400">{{ authService.currentUser()?.user_id }}</span>
                </div>
                <div class="flex justify-between py-1.5 border-b border-slate-800 text-slate-300">
                  <span class="text-slate-400">Email</span>
                  <span class="font-mono text-slate-200">{{ authService.currentUser()?.email }}</span>
                </div>
                <div class="flex justify-between py-1.5 border-b border-slate-800 text-slate-300">
                  <span class="text-slate-400">Joined</span>
                  <span class="text-slate-400">{{ authService.currentUser()?.created_at | date:'mediumDate' }}</span>
                </div>
              </div>

              <div class="pt-3 flex space-x-3">
                <button
                  (click)="logout()"
                  class="flex-1 py-2.5 bg-rose-600/20 hover:bg-rose-600/30 border border-rose-700/60 text-rose-300 font-semibold rounded-xl text-xs transition flex items-center justify-center space-x-2"
                >
                  <i class="fa-solid fa-arrow-right-from-bracket"></i>
                  <span>Sign Out</span>
                </button>
                <button
                  (click)="onClose.emit()"
                  class="flex-1 py-2.5 bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold rounded-xl text-xs transition"
                >
                  Close
                </button>
              </div>
            </div>
          } @else {
            <!-- View 2: Login or Register Forms -->
            <div class="flex border-b border-slate-800 mb-5">
              <button
                (click)="switchMode('login')"
                class="flex-1 pb-3 text-xs font-semibold border-b-2 transition"
                [ngClass]="mode() === 'login' ? 'border-indigo-500 text-indigo-400' : 'border-transparent text-slate-400 hover:text-slate-200'"
              >
                Sign In
              </button>
              <button
                (click)="switchMode('register')"
                class="flex-1 pb-3 text-xs font-semibold border-b-2 transition"
                [ngClass]="mode() === 'register' ? 'border-indigo-500 text-indigo-400' : 'border-transparent text-slate-400 hover:text-slate-200'"
              >
                Register
              </button>
            </div>

            <!-- Login Form -->
            @if (mode() === 'login') {
              <form (ngSubmit)="submitLogin()" class="space-y-4">
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1.5">Username or Email</label>
                  <input
                    type="text"
                    [(ngModel)]="loginData.username"
                    name="username"
                    required
                    placeholder="Enter username or email"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1.5">Password</label>
                  <input
                    type="password"
                    [(ngModel)]="loginData.password"
                    name="password"
                    required
                    placeholder="••••••••"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>

                <button
                  type="submit"
                  [disabled]="isLoading()"
                  class="w-full mt-2 py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-semibold rounded-xl text-xs transition shadow-md shadow-indigo-600/30 flex items-center justify-center space-x-2"
                >
                  @if (isLoading()) {
                    <i class="fa-solid fa-spinner fa-spin"></i>
                    <span>Authenticating...</span>
                  } @else {
                    <i class="fa-solid fa-lock-open"></i>
                    <span>Sign In</span>
                  }
                </button>
              </form>
            }

            <!-- Register Form -->
            @if (mode() === 'register') {
              <form (ngSubmit)="submitRegister()" class="space-y-3.5">
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1">Username</label>
                  <input
                    type="text"
                    [(ngModel)]="registerData.username"
                    name="reg_username"
                    required
                    placeholder="Unique username"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1">Email</label>
                  <input
                    type="email"
                    [(ngModel)]="registerData.email"
                    name="reg_email"
                    required
                    placeholder="user@example.com"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1">Full Name (Optional)</label>
                  <input
                    type="text"
                    [(ngModel)]="registerData.full_name"
                    name="reg_fullname"
                    placeholder="e.g. Marie Curie"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>
                <div>
                  <label class="block text-xs font-medium text-slate-300 mb-1">Password (min 6 chars)</label>
                  <input
                    type="password"
                    [(ngModel)]="registerData.password"
                    name="reg_password"
                    required
                    placeholder="••••••••"
                    class="w-full bg-slate-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                  />
                </div>

                <button
                  type="submit"
                  [disabled]="isLoading()"
                  class="w-full mt-2 py-2.5 bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 disabled:opacity-50 text-white font-semibold rounded-xl text-xs transition shadow-md flex items-center justify-center space-x-2"
                >
                  @if (isLoading()) {
                    <i class="fa-solid fa-spinner fa-spin"></i>
                    <span>Registering...</span>
                  } @else {
                    <i class="fa-solid fa-user-plus"></i>
                    <span>Create Account</span>
                  }
                </button>
              </form>
            }
          }
        </div>
      </div>
    </div>
  `
})
export class AuthModalComponent {
  authService = inject(AuthService);

  @Output() onClose = new EventEmitter<void>();

  mode = signal<'login' | 'register'>('login');
  isLoading = signal<boolean>(false);
  errorMessage = signal<string | null>(null);
  successMessage = signal<string | null>(null);

  loginData: LoginRequest = {
    username: '',
    password: ''
  };

  registerData: RegisterRequest = {
    username: '',
    email: '',
    password: '',
    full_name: ''
  };

  switchMode(newMode: 'login' | 'register'): void {
    this.mode.set(newMode);
    this.errorMessage.set(null);
    this.successMessage.set(null);
  }

  submitLogin(): void {
    if (!this.loginData.username || !this.loginData.password) {
      this.errorMessage.set('Please enter both username and password.');
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set(null);

    this.authService.login(this.loginData).subscribe({
      next: (res) => {
        this.isLoading.set(false);
        this.successMessage.set(`Welcome back, ${res.username}!`);
        setTimeout(() => this.onClose.emit(), 800);
      },
      error: (err) => {
        this.isLoading.set(false);
        this.errorMessage.set(err.error?.detail || 'Authentication failed. Please check credentials.');
      }
    });
  }

  submitRegister(): void {
    if (!this.registerData.username || !this.registerData.email || !this.registerData.password) {
      this.errorMessage.set('Please fill out all required fields.');
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set(null);

    this.authService.register(this.registerData).subscribe({
      next: (res) => {
        this.isLoading.set(false);
        this.successMessage.set(`Account created! Welcome, ${res.username}.`);
        setTimeout(() => this.onClose.emit(), 800);
      },
      error: (err) => {
        this.isLoading.set(false);
        this.errorMessage.set(err.error?.detail || 'Registration failed. Please check information.');
      }
    });
  }

  logout(): void {
    this.authService.logout();
    this.onClose.emit();
  }
}
