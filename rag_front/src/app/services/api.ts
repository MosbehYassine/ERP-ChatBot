import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

@Injectable({
  providedIn: 'root'
})
export class ApiService {
  private baseUrl = 'http://127.0.0.1:8000/api'; // URL backend

  constructor(private http: HttpClient) {}

  post(path: string, body: any): Observable<any> {
    return this.http.post(`${this.baseUrl}${path}`, body);
  }

  get(path: string): Observable<any> {
    return this.http.get(`${this.baseUrl}${path}`);
  }

  delete(path: string): Observable<any> {
    return this.http.delete(`${this.baseUrl}${path}`);
  }
}

